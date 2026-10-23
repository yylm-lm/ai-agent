from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ToolErrorMiddleware,
    after_model,
    wrap_model_call,
)
from langchain_core.messages import SystemMessage
import sqlite3
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from dotenv import load_dotenv

from langgraph.prebuilt import ToolRuntime

from context_manager import ContextManager, message_content, message_role
from rolling_state import RollingStateStore, update_from_messages

load_dotenv()

MEMORY_CATEGORIES = ("profile", "preference", "project", "knowledge")

# 上下文管理：默认按 **token 预算**（HOT_WINDOW_TOKENS = 32768）。
#
# **不要传 keep_turns**：那会走旧的「按轮次裁剪」分支，绕过 token 预算。
# 实测差异很大（600 条消息 / 36,100 tokens 的对话）：
#     keep_turns=6  -> 保留 18 条（只剩最近 6 轮，前面的全丢）
#     默认预算      -> 保留 560 条（用满 32,740 / 32,768）
# 按轮次裁剪对「一句『好的』(8 tokens)」和「一条工具长输出 (655 tokens)」
# 一视同仁，这正是 7.3 要解决的问题。
context_manager = ContextManager(max_related_per_category=5)


def make_thread_id(user_id: str, session_id: str) -> str:
    """把 user 与 session 拼成 thread_id，避免不同用户共用同一会话状态。"""
    return f"{user_id}:{session_id}"


@dataclass
class Context:
    user_id: str


@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气情况"""
    return f"城市{city}的天气是晴天"


@tool
def calculator(a: int, b: int, op: str) -> str:
    """对两个数进行加减乘除"""
    if op == "+":
        return str(a + b)
    elif op == "-":
        return str(a - b)
    elif op == "*":
        return str(a * b)
    elif op == "/":
        return str(a / b)
    else:
        return "不支持的运算符"


@tool
def record_decision(text: str) -> str:
    """记录**本次会话内**的一个关键决策，防止后面走回头路。

    用途：你做了一个选择、排除了一条路线时的即时记录。
    记录后会一直出现在状态栏（## Rolling State）里，不必重复解释。

    **不要用它存跨会话的长期事实** —— 那是 save_memory 的职责。

    例子：
    - 「放弃方案A，因为它处理不了并发」
    - 「先修索引再加缓存，顺序不能反」
    - 「确认是 GC 问题，不是连接池」

    判断口诀：只是这一轮任务里「决定了往哪走、不走哪条」→ 这里；
    下次开新会话也想知道 → save_memory。
    """
    return f"已记录决策：{text}"


@tool
def write_todos(todos: list[dict]) -> str:
    """更新当前任务的待办清单。

    传入完整列表，每项形如 {"content": "改 auth.ts", "status": "pending"}。
    status 可用：pending（未开始）/ in_progress（进行中）/ completed（已完成）。
    切换任务时调用，让状态里的焦点始终是最新的。
    """
    if not isinstance(todos, list):
        return "todos 必须是列表"
    done = sum(1 for t in todos
               if isinstance(t, dict)
               and str(t.get("status")) in ("completed", "done"))
    return f"已更新待办：{len(todos)} 项，完成 {done} 项"


class MemoryStore:
    """长期记忆存储（SQLite）。

    **线程安全说明**：底层只有一个 sqlite3 连接，而 `check_same_thread=False`
    只是关掉了「跨线程检查」，并不让连接本身线程安全。Agent 运行时可能
    并发调用工具（如摘要与工具同时进行），实测会抛
    `InterfaceError: bad parameter or other API misuse`，
    甚至读到乱码字段（`Could not decode to UTF-8`）。

    所以所有 DB 操作都走 `self._lock`。读操作也加锁——SQLite 连接不是
    为并发读设计的，混用会互相踩状态。
    """

    def __init__(self, db_path="agent.db"):
        self.conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
        )
        self._lock = threading.RLock()
        self._ensure_schema()
        self.conn.commit()

    def _table_columns(self, table: str) -> set[str]:
        with self._lock:
            return {
                row[1]
                for row in self.conn.execute(f"PRAGMA table_info({table})")
            }

    def _ensure_schema(self):
        tables = {
            row[0]
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "memories" not in tables:
            self._create_versioned_table("memories")
            return

        columns = self._table_columns("memories")
        needs_rebuild = "version" not in columns or "is_current" not in columns
        if needs_rebuild:
            self._migrate_to_versioned()
            return

        # 补齐缺列（已是版本表但缺个别字段时）
        if "created_at" not in columns:
            self.conn.execute(
                "ALTER TABLE memories "
                "ADD COLUMN created_at TEXT NOT NULL DEFAULT ''"
            )
        if "change_reason" not in columns:
            self.conn.execute(
                "ALTER TABLE memories "
                "ADD COLUMN change_reason TEXT NOT NULL DEFAULT ''"
            )
        if "updated_at" not in columns:
            self.conn.execute(
                "ALTER TABLE memories "
                "ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''"
            )

    def _create_versioned_table(self, name: str):
        self.conn.execute(
            f"""
            CREATE TABLE {name} (
                user_id TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'knowledge',
                version INTEGER NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT '',
                change_reason TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (user_id, memory_key, version)
            )
            """
        )

    def _migrate_to_versioned(self):
        columns = self._table_columns("memories")
        has_category = "category" in columns
        has_updated_at = "updated_at" in columns

        self._create_versioned_table("memories_versioned")

        select_category = (
            "category" if has_category else "'knowledge'"
        )
        select_updated = (
            "updated_at" if has_updated_at else "''"
        )
        self.conn.execute(
            f"""
            INSERT INTO memories_versioned (
                user_id, memory_key, memory_value, category,
                version, is_current, created_at, updated_at, change_reason
            )
            SELECT
                user_id,
                memory_key,
                memory_value,
                {select_category},
                1,
                1,
                {select_updated},
                {select_updated},
                'migrated'
            FROM memories
            """
        )
        self.conn.execute("DROP TABLE memories")
        self.conn.execute(
            "ALTER TABLE memories_versioned RENAME TO memories"
        )

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _get_current_row(self, user_id: str, key: str):
        with self._lock:
            return self.conn.execute(
                """
                SELECT memory_value, category, version
                FROM memories
                WHERE user_id = ? AND memory_key = ? AND is_current = 1
                """,
                (user_id, key),
            ).fetchone()

    def save(
        self,
        user_id: str,
        key: str,
        value: str,
        category: str = "knowledge",
        change_reason: str = "",
    ):
        if category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"无效 category: {category}，"
                f"可选值: {', '.join(MEMORY_CATEGORIES)}"
            )
        # 读-改-写必须是一个原子操作，否则并发下会写出重复版本号
        with self._lock:
            return self._save_locked(user_id, key, value, category, change_reason)

    def _save_locked(
        self,
        user_id: str,
        key: str,
        value: str,
        category: str,
        change_reason: str,
    ):
        current = self._get_current_row(user_id, key)
        if current is not None:
            cur_value, cur_category, cur_version = current
            if cur_value == value and cur_category == category:
                return {
                    "key": key,
                    "value": value,
                    "category": category,
                    "version": cur_version,
                    "changed": False,
                }

            self.conn.execute(
                """
                UPDATE memories
                SET is_current = 0
                WHERE user_id = ? AND memory_key = ? AND is_current = 1
                """,
                (user_id, key),
            )
            next_version = cur_version + 1
            reason = change_reason.strip() or "updated"
        else:
            next_version = 1
            reason = change_reason.strip() or "initial"

        ts = self._now()
        self.conn.execute(
            """
            INSERT INTO memories (
                user_id, memory_key, memory_value, category,
                version, is_current, created_at, updated_at, change_reason
            )
            VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                user_id,
                key,
                value,
                category,
                next_version,
                ts,
                ts,
                reason,
            ),
        )
        self.conn.commit()
        return {
            "key": key,
            "value": value,
            "category": category,
            "version": next_version,
            "change_reason": reason,
            "changed": True,
        }

    def get(self, user_id: str, category: str | None = None):
        if category is not None and category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"无效 category: {category}，"
                f"可选值: {', '.join(MEMORY_CATEGORIES)}"
            )

        with self._lock:
            if category is None:
                rows = self.conn.execute(
                    """
                    SELECT memory_key, memory_value, category, version,
                           updated_at, change_reason
                    FROM memories
                    WHERE user_id = ? AND is_current = 1
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    """
                    SELECT memory_key, memory_value, category, version,
                           updated_at, change_reason
                    FROM memories
                    WHERE user_id = ? AND is_current = 1 AND category = ?
                    ORDER BY updated_at DESC
                    """,
                    (user_id, category),
                ).fetchall()

        return [
            {
                "key": key,
                "value": value,
                "category": category_value,
                "version": version,
                "updated_at": updated_at,
                "change_reason": change_reason,
            }
            for key, value, category_value, version, updated_at, change_reason
            in rows
        ]

    def get_history(self, user_id: str, key: str):
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT memory_key, memory_value, category, version,
                       is_current, created_at, updated_at, change_reason
                FROM memories
                WHERE user_id = ? AND memory_key = ?
                ORDER BY version ASC
                """,
                (user_id, key),
            ).fetchall()

        return [
            {
                "key": memory_key,
                "value": value,
                "category": category,
                "version": version,
                "is_current": bool(is_current),
                "created_at": created_at,
                "updated_at": updated_at,
                "change_reason": change_reason,
            }
            for (
                memory_key,
                value,
                category,
                version,
                is_current,
                created_at,
                updated_at,
                change_reason,
            ) in rows
        ]

    def restore(
        self,
        user_id: str,
        key: str,
        version: int,
        change_reason: str = "restore",
    ):
        with self._lock:
            row = self.conn.execute(
                """
                SELECT memory_value, category
                FROM memories
                WHERE user_id = ? AND memory_key = ? AND version = ?
                """,
                (user_id, key, version),
            ).fetchone()
        if row is None:
            raise ValueError(f"未找到记忆 {key} 的版本 {version}")

        value, category = row
        reason = change_reason.strip() or f"restore:v{version}"
        return self.save(
            user_id,
            key,
            value,
            category,
            change_reason=reason,
        )

    def close(self):
        with self._lock:
            self.conn.close()


memory_store = MemoryStore()


# 摘要提示词：默认的框架提示词是英文的，中文对话容易得到英文摘要，所以自定义。
# 要点：只保留「后续对话仍需要」的事实，不要复述寒暄。
SUMMARY_PROMPT = """你在为一个中文对话做**上下文压缩**。

把下面的对话内容压成一段简洁的中文摘要，供后续对话参考。

要求：
1. 只保留后续仍可能用到的事实：用户身份/偏好、已确认的结论、待办、关键数字与路径。
2. 丢弃寒暄、重复确认、已被推翻的方案。
3. 用陈述句罗列，不要写「用户说」之类的转述框架。
4. 如果已有旧摘要，把它和新内容**合并**，不要重复罗列相同事实。
5. 直接输出摘要正文，不要任何前后缀。

{previous_block}
<new_messages>
{messages}
</new_messages>"""


def make_summarizer(model):
    """构造摘要函数：``(messages, previous="") -> str``。

    只在真的需要时才调用模型（由 ContextManager.should_summarize 控制）。
    失败时退回「不压缩」而不是让整个对话崩掉——摘要只是优化，不是必需。
    """

    def summarize(messages, previous: str = "") -> str:
        transcript = []
        for m in messages:
            role = message_role(m) if not isinstance(m, dict) else m.get("role", "")
            label = {
                "human": "用户", "user": "用户",
                "ai": "助手", "assistant": "助手",
                "tool": "工具", "system": "系统",
            }.get(str(role), str(role) or "消息")
            text = message_content(m) if not isinstance(m, dict) else str(m.get("content", ""))
            if not text.strip():
                continue
            transcript.append(f"{label}: {text}")

        if not transcript:
            return previous or ""

        previous_block = (
            f"<existing_summary>\n{previous}\n</existing_summary>\n"
            if previous else ""
        )
        prompt = SUMMARY_PROMPT.format(
            previous_block=previous_block,
            messages="\n".join(transcript),
        )
        try:
            resp = model.invoke(prompt)
            text = str(getattr(resp, "content", "") or "").strip()
            return text or previous or ""
        except Exception:
            # 摘要失败不应打断对话：退回旧摘要（可能为空）
            return previous or ""

    return summarize


def _thread_id_of(request) -> str:
    """从运行时取会话标识（摘要缓存按会话隔离）。"""
    info = getattr(request.runtime, "execution_info", None)
    tid = getattr(info, "thread_id", None) if info else None
    if tid:
        return str(tid)
    ctx = getattr(request.runtime, "context", None)
    return str(getattr(ctx, "user_id", "") or "")


def _build_apply_context_manager(model, cold_store=None,
                                 rolling_state_store=None):
    """生成挂到 create_agent 上的中间件。

    返回 **一个列表**（两个中间件）：
      1. `wrap_model_call`：检索历史 + 压缩 + 组装 system
      2. `after_model`：模型回答之后，把完整问答对索引进冷存储

    为什么索引要放在 after_model
    ----------------------------
    `wrap_model_call` 在模型**回答之前**执行，此时 Checkpoint 里
    只有 user 消息，索引进去的轮次 `assistant_content` 是空的。
    结果库里永远只有问题、没有答案，检索命不中答案 —— 实测踩过。

    `after_model` 在回答之后执行，能拿到完整问答对。

    为什么检索要放在索引之前（同一个模型调用内）
    ------------------------------------------
    若先索引当前轮，当前问题会立刻被自己检索到（距离 0、分数最高），
    把真正的历史挤掉。先检索、后索引，检索的才是「此前」的历史。
    """

    summarize = make_summarizer(model)

    @wrap_model_call
    def apply_context_manager(request, handler):
        """检索历史 + 压缩 + 组装 system（**不改 Checkpoint**）。"""
        source_messages = request.state.get("messages") or request.messages
        thread_id = _thread_id_of(request)

        # 平时不裁剪、不压缩；只有总量接近窗口上限时才传 summarize
        cm = context_manager
        use_summarize = summarize if cm.should_summarize(source_messages) else None

        prepared = cm.prepare(
            source_messages,
            request.runtime.context.user_id,
            memory_store,
            thread_id=thread_id,
            summarize=use_summarize,
            cold_store=cold_store,
            rolling_state_store=rolling_state_store,
        )
        return handler(
            request.override(
                messages=prepared["messages"],
                system_message=SystemMessage(content=prepared["system"]),
            )
        )

    @after_model
    def index_completed_turn(state, runtime):
        """模型回答后做两件事：

        1. 把完整问答对索引进冷存储，供后续轮次检索
        2. 从工具调用里**确定性**提取事件，更新滚动状态

        为什么滚动状态放在这里：`after_model` 时工具已执行完，
        能拿到完整的 tool_calls 与结果。
        """
        msgs = state.get("messages", [])
        info = getattr(runtime, "execution_info", None)
        tid = getattr(info, "thread_id", None) if info else None
        if not tid or not msgs:
            return None

        if cold_store is not None:
            try:
                cold_store.index_turns(str(tid), list(msgs))
            except Exception:
                pass

        if rolling_state_store is not None:
            try:
                st = rolling_state_store.load(str(tid))
                update_from_messages(st, list(msgs))
                rolling_state_store.save(st)
            except Exception:
                pass
        return None

    return [apply_context_manager, index_completed_turn]

    return apply_context_manager


@wrap_model_call
def apply_context_manager(request, handler):
    """仅召回 + 组装 system（**不含压缩**）。

    保留为模块级函数：不依赖具体 model，便于测试与独立使用。
    主程序 `main()` 用的是 `_build_apply_context_manager(model)`，
    在召回基础上额外做上下文压缩。
    """
    source_messages = request.state.get("messages") or request.messages
    prepared = context_manager.prepare(
        source_messages,
        request.runtime.context.user_id,
        memory_store,
        thread_id=_thread_id_of(request),
    )
    return handler(
        request.override(
            messages=prepared["messages"],
            system_message=SystemMessage(content=prepared["system"]),
        )
    )


# 工具执行时「可自愈」的异常类型。
# 这些通常是入参问题（如除零、类型不对、键不存在），模型看到错误后能改；
# 其余异常（框架 bug、IO 失败等）不在此列，会照常抛出，避免被静默吞掉。
RECOVERABLE_TOOL_ERRORS = (
    ZeroDivisionError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    OverflowError,
)


def on_tool_error(exc: Exception, request) -> str | None:
    """把「可自愈」的工具异常转成给模型看的错误消息。

    返回字符串 → 框架包成 ToolMessage(status="error")，模型能据此改正并重试。
    返回 None   → 异常照常向上抛出（这是该被发现的错误，不掩盖）。

    注意：参数校验失败（缺参、类型不符）由框架在工具执行前处理，
    不会走到这里；本函数只兜「函数体执行期间」的运行时异常。
    """
    if not isinstance(exc, RECOVERABLE_TOOL_ERRORS):
        return None

    tool_name = request.tool_call.get("name", "unknown")
    return (
        f"工具 {tool_name} 执行失败：{type(exc).__name__}: {exc}。"
        f"请检查入参后重试；若无法完成，请如实告知用户。"
    )


def create_memory_tools():

    @tool
    def save_memory(
        key: str,
        value: str,
        category: str,
        runtime: ToolRuntime[Context],
        change_reason: str = "",
    ) -> str:
        """保存或更新当前用户的**跨会话**长期记忆（支持版本，不覆盖历史）。

        用途：下次开新会话仍然想知道的事实。
        **不要用它记「本次任务里的取舍」** —— 那是 record_decision 的职责。

        category 必须是以下之一：
        - profile: 用户画像，如 tech_stack、职业、姓名
        - preference: 偏好，如 learning_style
        - project: 项目长期状态，如 agent_mvp_status
        - knowledge: 可复用的知识沉淀，如 spring_issue_001 的根因与解决步骤

        判断口诀：下次开新会话也想知道 → 这里；
        只是这一轮「决定了往哪走、不走哪条」→ record_decision。

        更新已有记忆时请填写 change_reason，说明为何变更。
        """
        user_id = runtime.context.user_id
        try:
            result = memory_store.save(
                user_id,
                key,
                value,
                category,
                change_reason=change_reason,
            )
        except ValueError as exc:
            return str(exc)

        if not result.get("changed", True):
            return (
                f"记忆未变化，仍为 v{result['version']}："
                f"[{category}] {key} = {value}"
            )
        return (
            f"已保存记忆 v{result['version']}："
            f"[{category}] {key} = {value}"
            f"（原因: {result.get('change_reason', '')}）"
        )

    @tool
    def get_memory(
        runtime: ToolRuntime[Context],
        category: str = "",
    ) -> str:
        """获取当前用户的当前有效长期记忆（仅 is_current）。

        category 可选：留空查全部；或指定
        profile / preference / project / knowledge 按类别查询。
        """
        user_id = runtime.context.user_id
        category_filter = category.strip() or None
        try:
            memories = memory_store.get(user_id, category_filter)
        except ValueError as exc:
            return str(exc)

        if not memories:
            if category_filter:
                return f"该用户暂无 category={category_filter} 的记忆"
            return "该用户暂无长期记忆"

        return str(memories)

    @tool
    def get_memory_history(
        key: str,
        runtime: ToolRuntime[Context],
    ) -> str:
        """查看某条记忆的全部历史版本（含 change_reason）。"""
        user_id = runtime.context.user_id
        history = memory_store.get_history(user_id, key)
        if not history:
            return f"未找到记忆 key={key} 的历史"
        return str(history)

    @tool
    def restore_memory(
        key: str,
        version: int,
        runtime: ToolRuntime[Context],
        change_reason: str = "",
    ) -> str:
        """将某条记忆恢复为指定历史版本（追加为新版本，不删除历史）。"""
        user_id = runtime.context.user_id
        try:
            result = memory_store.restore(
                user_id,
                key,
                version,
                change_reason=change_reason,
            )
        except ValueError as exc:
            return str(exc)

        return (
            f"已恢复记忆 {key} 到内容版本来源 v{version}，"
            f"现为 v{result['version']}："
            f"[{result['category']}] {result['value']}"
        )

    return [
        save_memory,
        get_memory,
        get_memory_history,
        restore_memory,
    ]


def create_coding_tools():
    """把文件与终端工具包装成 LangChain 工具。

    工具集参照主流 coding agent（Claude Code 6 个核心 / Cline 6 个）：

    | 工具 | 作用 |
    |---|---|
    | read_file | 读文件（带行号，可分段） |
    | write_file | 创建或覆盖（覆盖前必须先读） |
    | patch_file | old → new 精确替换（必须唯一） |
    | list_files | 列目录 |
    | search_files | 按正则搜内容 |
    | run_command | 执行 shell 命令 |

    **没有删除工具**（按用户要求）。注意 `run_command` 仍可执行 `rm`——
    这是刻意的：不给专门的删除原语，但不为禁用删除而削掉 shell 能力。
    """
    from tools_fs import FileTools, PathError
    from tools_shell import CommandError, ShellTools

    fs = FileTools()
    shell = ShellTools()

    @tool
    def read_file(path: str, offset: int = 1, limit: int = 2000) -> str:
        """读取文件内容（带行号）。

        path 相对项目根目录。大文件用 offset/limit 分段读，不要一次读完。
        修改文件前**必须先读**，否则 patch_file 会拒绝。
        """
        try:
            return fs.read_file(path, offset=offset, limit=limit)
        except PathError as exc:
            raise ValueError(str(exc)) from None

    @tool
    def list_files(path: str = ".", depth: int = 1) -> str:
        """列出目录内容。depth 控制递归层级（1=只看当前层，最大 3）。"""
        try:
            return fs.list_files(path, depth=depth)
        except PathError as exc:
            raise ValueError(str(exc)) from None

    @tool
    def search_files(pattern: str, path: str = ".",
                     include: str = "*") -> str:
        """按正则表达式搜索文件内容，返回 文件:行号: 内容。

        include 是文件名过滤，如 "*.py"。
        找代码比逐个 read_file 快得多。
        """
        try:
            return fs.search_files(pattern, path=path, include=include)
        except (PathError, ValueError) as exc:
            raise ValueError(str(exc)) from None

    @tool
    def write_file(path: str, content: str) -> str:
        """创建新文件或**整体覆盖**已有文件。

        覆盖已存在的文件前必须先 read_file，否则拒绝——
        防止用旧认知覆盖掉别处的修改。

        局部修改请用 patch_file，不要用本工具覆盖整个文件。
        """
        try:
            return fs.write_file(path, content)
        except (PathError, ValueError, OSError) as exc:
            raise ValueError(str(exc)) from None

    @tool
    def patch_file(path: str, old: str, new: str,
                   replace_all: bool = False) -> str:
        """精确替换：把文件里的 old 替换成 new。

        三条硬性检查：
        1. 修改前必须先 read_file 该文件
        2. old 必须原样出现在文件里（空白、缩进要完全一致）
        3. old 必须**只出现一次**；出现多次时报错，请提供更多上下文
           让它唯一，或显式传 replace_all=True 全部替换

        这是改代码的首选方式，比 write_file 覆盖整文件安全。
        """
        try:
            return fs.patch_file(path, old, new, replace_all=replace_all)
        except (PathError, ValueError, OSError) as exc:
            raise ValueError(str(exc)) from None

    @tool
    def run_command(command: str, timeout: int = 60, cwd: str = "") -> str:
        """执行 shell 命令，返回 stdout / stderr / 退出码。

        cwd 默认项目根目录（必须在工作区内）。
        timeout 默认 60 秒，上限 300 秒；超时会终止整棵进程树。

        典型用途：跑测试、装依赖、看 git 状态、执行脚本。
        输出超过 8000 字符会被截断——大输出请用 grep/head 收窄。
        """
        try:
            return shell.run_command(command, timeout=timeout, cwd=cwd)
        except (CommandError, ValueError) as exc:
            raise ValueError(str(exc)) from None

    return [read_file, list_files, search_files,
            write_file, patch_file, run_command]



def main() -> None:
    from langgraph.checkpoint.sqlite import SqliteSaver

    model = ChatOpenAI(
        model="deepseek-flash",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
    )

    conn = sqlite3.connect(
        "agent.db",
        check_same_thread=False,
    )
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()

    user_id = input("请输入 user_id：")
    session_id = input("请输入 session_id：")
    memory_tools = create_memory_tools()
    coding_tools = create_coding_tools()

    # 冷存储：对话历史的可检索副本（父子块 + 向量 + 重排）。
    # 独立 db 文件，与 Checkpoint / memories 分开，互不影响。
    from cold_store import ColdStore

    cold_store = ColdStore("cold.db")
    _health = cold_store.health()
    print(
        f"[冷存储] 语义检索={_health['semantic']} "
        f"重排={_health['rerank']} 维度={_health['dim']}"
    )
    if not _health["semantic"]:
        print(f"[冷存储] 向量不可用，已降级为关键词检索：{_health['last_error']}")

    # 滚动状态：从工具调用里确定性提取「会话到哪儿了」。
    # 独立 db，与 Checkpoint / memories / 冷存储分开。
    rolling_state_store = RollingStateStore("rolling.db")

    agent = create_agent(
        model=model,
        tools=[
            get_weather,
            calculator,
            *memory_tools,
            record_decision,
            write_todos,
            *coding_tools,
        ],
        middleware=[
            *_build_apply_context_manager(
                model,
                cold_store=cold_store,
                rolling_state_store=rolling_state_store,
            ),
            ToolErrorMiddleware(on_error=on_tool_error),
        ],
        checkpointer=checkpointer,
        context_schema=Context,
    )

    config = {
        "configurable": {
            "thread_id": make_thread_id(user_id, session_id),
        }
    }
    context = Context(user_id=user_id)

    while True:
        question = input("请输入问题：")
        if question == "退出":
            break

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            },
            config=config,
            context=context,
        )
        messages = result["messages"]

        print(f"当前返回的消息数量：{len(messages)}")
        for i, message in enumerate(messages):
            print(
                i,
                message.type,
                str(message.content)[:100],
            )
        print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
