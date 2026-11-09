from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ToolErrorMiddleware,
    after_model,
    wrap_model_call,
)
from langchain_core.messages import SystemMessage
import sqlite3
import os
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from dotenv import load_dotenv

# **必须先 bootstrap，再 import 本地模块。**
# 本文件在 `src/`，同目录的模块可直接 import；
# `bootstrap()` 负责把 `src/` 挂到 sys.path，并注册旧模块名别名。
from paths import ENV_FILE, bootstrap  # noqa: E402

bootstrap()

from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

import policy
from context_manager import ContextManager, message_content, message_role
from rolling_state import RollingStateStore, update_from_messages

load_dotenv(ENV_FILE)

MEMORY_CATEGORIES = ("profile", "preference", "project", "knowledge")

# 数据目录：所有本地数据库都放这里，**不用相对路径**。
#
# 为什么必须这么做：之前 `agent.db` / `cold.db` / `rolling.db`
# 都是相对当前目录的。别人从别的目录启动程序，会在那里新建空库 ——
# 表现为「之前的对话全丢了」，而且没有任何提示。
#
# 位置：工作区下的 `.agent_data/`（工作区由 tools_fs 决定，
# 默认是 agent 所在目录，可用 AGENT_WORKSPACE 覆盖）。
def data_dir() -> str:
    """返回存放本地数据库的目录，不存在则创建。

    **这里必须用 WORKSPACE_ROOT，不能用 paths.PROJECT_ROOT。**
    两者语义不同：
      PROJECT_ROOT  = 代码所在目录（agent 装在哪）
      WORKSPACE_ROOT = 用户要操作的项目目录（桌面 app 里用户可选）
    数据应该跟着**用户的项目**走，不是跟着代码走。
    桌面 app 里用户切了工作区，历史也要跟着切。
    """
    from tools_fs import WORKSPACE_ROOT

    path = os.path.join(WORKSPACE_ROOT, ".agent_data")
    os.makedirs(path, exist_ok=True)
    return path

def data_path(name: str) -> str:
    """返回某个数据库文件的完整路径。"""
    return os.path.join(data_dir(), name)


# ---------------------------------------------------------------------------
# 代码索引：进程级单例
#
# 为什么是单例：索引里存着 500+ 个子块的向量，重建要 20 多秒。
# 每次工具调用都重开连接会让 search_code 慢到没法用。
#
# 为什么用**文件**而不是内存库：索引要跨会话保留。
# 内存库在进程退出后就没了，下次启动又要重建。
# ---------------------------------------------------------------------------
_CODE_INDEX_CACHE: dict[str, object] = {}
_CODE_INDEX_LOCK = threading.RLock()


def _get_code_index(workspace: str | None = None):
    """拿到（必要时创建）代码索引。索引为空时返回 None。

    返回 None 的情况：
      - 索引库不存在（用户没建过）
      - 索引库为空（建过但没索引任何文件）
      - embedding 模型不可用

    调用方（search_code 工具）会据此给模型一句明确提示，
    而不是抛异常 —— 模型看到提示会改用 search_files。
    """
    from tools_fs import WORKSPACE_ROOT

    ws = os.path.realpath(workspace or WORKSPACE_ROOT)

    with _CODE_INDEX_LOCK:
        cached = _CODE_INDEX_CACHE.get(ws)
        if cached is not None:
            return cached

        db = os.path.join(data_dir(), "code_index.db")
        if not os.path.exists(db):
            return None

        try:
            from code_index import CodeIndex
            from cold_store import ColdStore

            # 复用同一个 embedding 模型（别初始化第二个）
            cold = ColdStore(":memory:")
            if not cold.semantic_available:
                return None
            idx = CodeIndex(db, cold_store=cold)
            stats = idx.stats(root=ws)
            if stats["units"] == 0:
                idx.close()
                cold.close()
                return None
            _CODE_INDEX_CACHE[ws] = idx
            return idx
        except Exception:  # noqa: BLE001
            return None


def build_code_index(workspace: str | None = None,
                     incremental: bool = True,
                     include_tests: bool = False) -> dict:
    """建立/更新代码索引，返回统计。

    供 `tools/build_code_index.py` 和桌面 app 的设置页调用。
    """
    from code_index import CodeIndex
    from cold_store import ColdStore
    from tools_fs import WORKSPACE_ROOT

    ws = os.path.realpath(workspace or WORKSPACE_ROOT)
    db = os.path.join(data_dir(), "code_index.db")

    cold = ColdStore(":memory:")
    if not cold.semantic_available:
        raise RuntimeError(
            "embedding 模型不可用，无法建立代码索引。"
            "检查 .models 缓存或网络。"
        )

    with _CODE_INDEX_LOCK:
        # 先关掉旧的缓存实例，避免两个连接同时写
        old = _CODE_INDEX_CACHE.pop(ws, None)
        if old is not None:
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass

        idx = CodeIndex(db, cold_store=cold)
        try:
            result = idx.index_code(ws, incremental=incremental,
                                    include_tests=include_tests)
            result.update(idx.stats(root=ws))
            _CODE_INDEX_CACHE[ws] = idx
            return result
        except Exception:
            idx.close()
            raise


def migrate_legacy_db(filename: str) -> str:
    """把旧位置（工作区根目录）的数据库迁移到数据目录。

    为什么需要：早期版本用相对路径存库，文件就在工作区根目录。
    改成 `.agent_data/` 之后，如果不迁移，用户会看到「历史全没了」——
    数据其实还在旧文件里，只是程序不再读它。

    规则：
      - 新位置已存在且**非空**  → 不覆盖，保留新库
      - 新位置不存在或为空      → 把旧库复制过去（用 copy 不用 move，
                                  原件留着更安全，确认无误后可手删）
    """
    new_path = data_path(filename)
    from tools_fs import WORKSPACE_ROOT as WORKSPACE_ROOT_FOR_DB

    old_path = os.path.join(WORKSPACE_ROOT_FOR_DB, filename)

    if os.path.abspath(new_path) == os.path.abspath(old_path):
        return new_path
    if not os.path.exists(old_path):
        return new_path

    def _db_has_data(path: str) -> bool:
        """判断数据库里是否有**实际数据行**（不只看表存不存在）。

        实测踩过的坑：`MemoryStore.__init__` 会先建表，
        于是新库里有 `memories` 表（但 0 行）。
        如果只看「有没有表」，就会误判为「非空」而跳过迁移 ——
        用户的 checkpoint 全丢。必须数行数。
        """
        try:
            conn = sqlite3.connect(path)
            try:
                tables = [
                    r[0] for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'")
                    if not r[0].startswith("sqlite_")
                ]
                for t in tables:
                    try:
                        n = conn.execute(
                            f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                    except Exception:
                        continue
                    if n > 0:
                        return True
                return False
            finally:
                conn.close()
        except Exception:
            return False

    if os.path.exists(new_path) and _db_has_data(new_path):
        return new_path  # 新库已有真实数据，不动

    try:
        import shutil

        shutil.copy2(old_path, new_path)
        print(f"[迁移] 已把 {filename} 从工作区根目录复制到 .agent_data/")
    except Exception as exc:  # noqa: BLE001
        print(f"[迁移] {filename} 复制失败（继续用旧库）：{exc}")
        return old_path
    return new_path


# 上下文管理：默认按 **token 预算**（HOT_WINDOW_TOKENS = 32768）。
#
# **不要传 keep_turns**：那会走旧的「按轮次裁剪」分支，绕过 token 预算。
# 实测差异很大（600 条消息 / 36,100 tokens 的对话）：
#     keep_turns=6  -> 保留 18 条（只剩最近 6 轮，前面的全丢）
#     默认预算      -> 保留 560 条（用满 32,740 / 32,768）
# 按轮次裁剪对「一句『好的』(8 tokens)」和「一条工具长输出 (655 tokens)」
# 一视同仁，这正是 7.3 要解决的问题。
context_manager = ContextManager(max_related_per_category=5)

# 单轮对话里最多允许几轮「模型 → 工具 → 模型」。
#
# 为什么必须有上限：模型可能陷入
#     改代码 → 跑测试 → 失败 → 再改 → 再失败 …
# 的死循环。LangGraph 的默认递归上限（25）会把这种情况变成
# GraphRecursionError，但错误信息对用户不可读。
#
# 这里显式设一个值，并在 main() 里把该异常翻译成「达到工具调用上限」。
# 25 是主流 coding agent 的常见量级（Claude Code / Cline 同数量级）。
#
# **2026-11 上调到 40**：真实任务验证显示，需要「自己找 bug」的任务
# （给症状不给位置）会先用若干轮探索 —— 确认解释器、看目录结构、
# 试跑代码 —— 才能定位。25 轮在小任务上够，在探索型任务上会耗尽。
#
# 上限存在的意义是防止死循环（改→跑→失败→再改），不是为了限制探索。
# 40 仍然能挡住死循环（每轮工具调用都有实际动作），但给了探索足够空间。
MAX_TOOL_ROUNDS = 40

# 需要人工确认的工具。
#
# 只拦**写操作**：读文件、列目录、搜索、跑命令都不拦
# —— 否则每读一个文件都要按一次回车，根本没法用。
#
# 为什么写操作要拦：改错文件的代价远大于多点一次回车。
# 主流 coding agent 都是这个策略（Claude Code 的 Edit/Write 要批准，
# Read/Grep 不用）。
#
# `git_commit` 也算写操作：它改变了仓库状态。虽然比改文件温和
# （随时能 reset），但让用户看一眼「要提交什么」是值得的。
CONFIRM_TOOLS = {
    "write_file": True,
    "patch_file": True,
    "git_commit": True,
}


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


# 长期记忆：放在数据目录里，不用相对路径（换目录启动不会丢）
memory_store = MemoryStore(migrate_legacy_db("agent.db"))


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
                # **必须用原子 update，不能 load + save。**
                #
                # `load()` 和 `save()` 各自有锁，但两者之间没有 ——
                # 并发时「读到的旧状态」会覆盖掉别人刚写的新状态。
                # 实测：8 线程 × 20 次读改写，期望 160 条实际只剩 26 条（丢 84%）。
                #
                # 这个中间件在每轮对话后触发，桌面 app 里虽然用 TURN_LOCK
                # 保证了单轮，但 CLI 和将来的并发场景没有这个保证。
                rolling_state_store.update(
                    str(tid),
                    lambda st: update_from_messages(st, list(msgs)),
                )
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


def create_coding_tools(workspace: str | None = None,
                        mode: str | None = None,
                        permission: str | None = None):
    """把文件与终端工具包装成 LangChain 工具。

    workspace：这批工具操作的项目根目录。桌面 app 里它是用户选的项目；
    不传则用 `tools_fs.WORKSPACE_ROOT`（默认 agent 所在目录，CLI 行为不变）。

    mode / permission：模式与权限（见 `policy.py`）。不传则用默认值
    （execute + workspace），此时**不额外包装**，行为与改造前完全一致。

    **必须显式传给 ShellTools / GitTools**：这两个类的默认值是
    「模块所在目录」，不传就会在 agent 安装目录里跑命令，
    而不是用户的项目 —— 表现为「改的文件不在预期位置」。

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
    from tools import FileTools, PathError
    from tools import CommandError, ShellTools

    mode, permission = policy.normalize(mode, permission)

    fs = FileTools(workspace)
    shell = ShellTools(workspace)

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
        """按正则表达式搜索文件**内容**，返回 文件:行号: 内容。

        include 是文件名过滤，如 "*.py"。
        找代码比逐个 read_file 快得多。

        注意：这是搜内容。要找**文件**（如「所有测试文件」）用 glob_files。
        """
        try:
            return fs.search_files(pattern, path=path, include=include)
        except (PathError, ValueError) as exc:
            raise ValueError(str(exc)) from None

    @tool
    def glob_files(pattern: str, path: str = ".") -> str:
        """按**文件名模式**查找文件（不搜内容）。

        支持 glob 语法：
        - `*.py`        所有 py 文件（递归各层）
        - `**/*.py`     同上，显式递归
        - `src/**/*.ts` 指定目录下递归
        - `test_*.py`   测试文件

        用途：找「所有测试文件」「所有配置文件」这类按名字定位的任务。
        按内容找用 search_files。
        """
        try:
            return fs.glob_files(pattern, path=path)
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

    # ---------- git ----------
    from tools import GitError, GitTools

    git = GitTools(workspace)

    @tool
    def git_status() -> str:
        """查看工作区的改动（哪些文件被改了）。

        改完代码后建议先看一眼，确认改的是预期的文件。
        """
        try:
            return git.git_status()
        except GitError as exc:
            raise ValueError(str(exc)) from None

    @tool
    def git_diff(path: str = "", staged: bool = False) -> str:
        """查看具体改了什么（逐行 diff）。

        path 留空看全部；只看某个文件就传路径。
        提交前用它确认改动内容是否符合预期。
        """
        try:
            return git.git_diff(path=path, staged=staged)
        except (GitError, ValueError) as exc:
            raise ValueError(str(exc)) from None

    @tool
    def git_commit(message: str = "", paths: list[str] | None = None) -> str:
        """把当前改动提交到 git，方便出问题时回退。

        message 留空则按改动文件自动生成。
        paths 留空提交全部改动；指定则只提交这些文件。

        **只做本地提交，不 push**。push 影响别人，必须由人手动做。
        建议：完成一个小阶段就提交一次，不要攒一大坨。
        """
        try:
            return git.git_commit(message=message, paths=paths)
        except (GitError, ValueError) as exc:
            raise ValueError(str(exc)) from None

    @tool
    def git_restore(path: str) -> str:
        """把一个**已跟踪**文件的改动还原到上次提交的状态。

        用于改错之后回退。注意：新建的未跟踪文件无法用它还原
        （删除文件不在本工具的能力范围内）。
        """
        try:
            return git.git_restore(path)
        except (GitError, ValueError) as exc:
            raise ValueError(str(exc)) from None

    # ---------- 代码语义检索 ----------
    #
    # 索引是**可选能力**：没有索引时这个工具返回一句明确的提示，
    # 而不是抛异常 —— 模型看到提示就会改用 search_files。
    @tool
    def search_code(query: str, top_k: int = 5) -> str:
        """语义检索代码库：用自然语言描述你想找的代码。

        适用场景（你知道「要干什么」，不知道「在哪个函数」）：
        - "哪里处理 token 过期"
        - "怎么做向量检索"
        - "哪个函数负责写文件"

        **不适用**（用别的工具更快）：
        - 找**具体字符串** → search_files（正则搜内容）
        - 找**文件名** → glob_files
        - 知道文件了想读全文 → read_file

        返回 `文件:行号 函数名` + 签名 + 命中片段。
        """
        idx = _get_code_index(workspace or fs.workspace)
        if idx is None:
            return (
                "[代码索引未启用] 现在只能用 search_files（正则搜内容）"
                "或 glob_files（按文件名找）。\n"
                "启用方式：在设置里打开「代码索引」，或运行 "
                "`python tools/build_code_index.py`。"
            )
        try:
            hits = idx.retrieve_code(query, top_k=max(1, min(top_k, 20)))
        except Exception as exc:  # noqa: BLE001
            return f"[检索失败] {type(exc).__name__}: {exc}"

        if not hits:
            return (f"[无匹配] {query!r} 没找到相关代码。\n"
                    f"试试换一种说法，或用 search_files 搜具体字符串。")

        lines = [f"[代码检索 {len(hits)} 条]"]
        for i, h in enumerate(hits, 1):
            lines.append(
                f"\n{i}. {h['path']}:{h['start_line']}-{h['end_line']}  "
                f"{h['name']}  [{h['kind']}]"
            )
            if h.get("signature"):
                lines.append(f"   {h['signature'][:160]}")
            body = (h.get("text") or "").strip()
            if body:
                snippet = body[:400].replace("\n", "\n   ")
                lines.append(f"   ---\n   {snippet}")
        return "\n".join(lines)

    # ---------- 项目骨架 ----------
    @tool
    def project_map(focus: str = "", token_budget: int = 4000) -> str:
        """查看项目骨架：所有 Python 文件 + 类/函数签名 + 文档首行。

        **什么时候用它**：刚接触一个项目、或想知道「这个功能大概在哪一层」。
        它一次给出整体结构，比 list_files 递归 + 逐个 read_file 快得多。

        **什么时候不用**：
        - 知道具体文件名 → 直接 read_file
        - 知道具体字符串 → search_files
        - 能描述功能但不知位置 → search_code（更精准）

        参数：
        - focus：可关注点，如 "检索"、"缓存"。命中的符号会标 ★
        - token_budget：预算上限，默认 4000。预算紧时只列文件名。

        返回的是**骨架**（只有签名和文档首行），不是实现。
        """
        from repo_map import build_repo_map

        ws = workspace or fs.workspace
        try:
            return build_repo_map(
                ws,
                token_budget=max(500, min(int(token_budget), 20000)),
                focus=focus,
            )
        except Exception as exc:  # noqa: BLE001
            return f"[生成失败] {type(exc).__name__}: {exc}"

    tools = [read_file, list_files, search_files, glob_files,
             write_file, patch_file, run_command,
             git_status, git_diff, git_commit, git_restore,
             search_code, project_map]
    return _apply_policy(tools, mode, permission)


def _apply_policy(tools: list, mode: str, permission: str) -> list:
    """给工具套一层「模式 + 权限」门禁。

    为什么用包装而不是在 middleware 里拦
    ------------------------------------
    中间件只覆盖 app 那条路径；CLI（main()）、评估集、以及将来任何
    直接调 `create_coding_tools()` 的地方都会绕过。门禁放在**工具的
    构造处**，就不存在「哪条入口忘了接」的问题。

    为什么拒绝要 raise 而不是静默返回空
    ----------------------------------
    静默返回会让模型以为操作成功了，接着往下走 —— 计划模式下
    它可能声称"已修改"而实际上一个字都没写。抛 ValueError 会被
    `ToolErrorMiddleware` 转成工具错误消息喂回模型，模型能读到
    "计划模式下不执行"，于是正确地改为输出方案。

    实现方式：不开新包装类型，直接给每个工具的 `.func` 换成一个
    先查策略再转调原函数的小闭包。`StructuredTool` 的 name /
    description / args 全部保持原样，所以工具列表、文档表、
    `tool_meta()` 都不受影响。
    """
    if mode == policy.DEFAULT_MODE and permission == policy.DEFAULT_PERMISSION:
        return tools          # 默认策略下不额外包一层

    for tool in tools:
        name = getattr(tool, "name", "")
        original = tool.func
        if original is None:
            continue

        def make(tool_name: str, func):
            def gated(*args, **kwargs):
                # run_command 的判断需要看 command 参数，
                # 这里把实参绑回形参名，供 policy 读取。
                bound = {}
                try:
                    import inspect

                    sig = inspect.signature(func)
                    bound = dict(sig.bind_partial(*args, **kwargs).arguments)
                except Exception:
                    bound = dict(kwargs)
                allowed, reason = policy.check(
                    mode, permission, tool_name, bound)
                if not allowed:
                    raise ValueError(f"[策略拒绝] {reason}")
                return func(*args, **kwargs)

            gated.__name__ = getattr(func, "__name__", "gated")
            gated.__doc__ = getattr(func, "__doc__", "")
            return gated

        tool.func = make(name, original)
    return tools



def main() -> None:
    from langgraph.checkpoint.sqlite import SqliteSaver

    model = ChatOpenAI(
        model="deepseek-flash",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
        # **超时和重试必须设。**
        #
        # 不设的话，网络抖动会让一次工具调用永久挂住 ——
        # 用户看到的是「程序卡住了」，没有任何提示，只能强杀。
        #
        # 这两个值和桌面 app（server.py）保持一致：
        # 同一套 agent，两个入口的健壮性不该有差别。
        timeout=120,
        max_retries=2,
    )

    conn = sqlite3.connect(
        migrate_legacy_db("agent.db"),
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

    cold_store = ColdStore(migrate_legacy_db("cold.db"))
    _health = cold_store.health()
    print(
        f"[冷存储] 语义检索={_health['semantic']} "
        f"重排={_health['rerank']} 维度={_health['dim']}"
    )
    if not _health["semantic"]:
        print(f"[冷存储] 向量不可用，已降级为关键词检索：{_health['last_error']}")

    # 滚动状态：从工具调用里确定性提取「会话到哪儿了」。
    # 独立 db，与 Checkpoint / memories / 冷存储分开。
    rolling_state_store = RollingStateStore(migrate_legacy_db("rolling.db"))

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
            # 写操作前暂停，等用户确认。只拦 write_file / patch_file，
            # 读类工具直接执行（见 CONFIRM_TOOLS 的说明）。
            HumanInTheLoopMiddleware(interrupt_on=CONFIRM_TOOLS),
            ToolErrorMiddleware(on_error=on_tool_error),
        ],
        checkpointer=checkpointer,
        context_schema=Context,
    )

    config = {
        "configurable": {
            "thread_id": make_thread_id(user_id, session_id),
        },
        # 工具调用轮数上限，防止「改-跑-失败-再改」死循环。
        # 触发时抛 GraphRecursionError，main() 会翻译成可读提示。
        "recursion_limit": MAX_TOOL_ROUNDS,
    }
    context = Context(user_id=user_id)

    while True:
        try:
            question = input("请输入问题：")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if question.strip() in ("退出", "exit", "quit"):
            break
        if not question.strip():
            continue

        # **不要在这里崩掉整个会话**。
        #
        # 修复前这里是裸调用：一次网络抖动、一次 API 限流、
        # 一次工具异常穿透，整个程序就退出了 —— 历史还在 agent.db 里，
        # 但用户得重新启动、重新输入 user_id 才能接着聊。
        #
        # 现在分三类处理：
        #   Ctrl+C      → 中断本轮，回到输入提示（不是退出程序）
        #   GraphRecursionError → 工具循环太多，提示并保留历史
        #   其他异常    → 打印原因，回到输入提示
        try:
            _run_turn_streaming(agent, question, config, context)
        except KeyboardInterrupt:
            print("\n[已中断本轮] 历史已保留，可以继续提问。")
            continue
        except Exception as exc:  # noqa: BLE001 - 顶层必须兜住
            name = type(exc).__name__
            if "Recursion" in name or "recursion" in str(exc).lower():
                print(
                    f"\n[达到工具调用上限 {MAX_TOOL_ROUNDS} 轮] "
                    f"本轮已停止。历史已保留。\n"
                    f"建议把任务拆小一点，或直接说明要改哪个文件。"
                )
            else:
                print(f"\n[本轮出错] {name}: {exc}")
                print("历史已保留，可以重试或换个说法。")
            continue


def _run_turn_streaming(agent, question: str, config: dict,
                        context: "Context") -> None:
    """流式跑一轮：模型文本逐 token 打印，工具调用打单行摘要。

    为什么需要流式
    --------------
    `agent.invoke` 要等整轮（可能包含多次工具调用）全部跑完才返回。
    一个改代码任务动辄几十秒，期间屏幕一片空白，用户不知道它在干什么。

    **只打印模型文本，不打印工具输出**
    ----------------------------------
    `stream_mode="messages"` 会同时吐出工具消息。如果原样打印，
    一次 `read_file` 就会把整个文件倒到屏幕上，把真正的回答冲走。
    所以工具消息只显示一行摘要（工具名 + 关键参数），
    完整输出留给滚动状态和冷存储。

    三个必须小心的地方（都是实测踩过的）
    ------------------------------------
    1. **只有流式本身不可用才退回 invoke**
       无条件 `except Exception` 会把 401 / 超时 / 模型报错全重试一次，
       真实原因被二次失败掩盖。

    2. **退回 invoke 后不能直接 return**
       invoke 同样会在写操作前挂起。若在退回分支 return，
       确认流程被跳过，写操作会**静默执行**。

    3. **流式失败会污染 state，退回时必须用干净状态**
       实测：流式抛异常前可能已经把 `[human]` 甚至 `[human, ai]`
       写进 checkpoint。此时再用同一份 payload 调 invoke，
       会得到 `[human, human, ai]`（用户消息重复）或直接跳过工具调用。
       所以退回时传 `None` 让图从当前状态继续，而不是重新提交消息。
    """
    printed_any = False
    printed_newline = True

    def _emit(text: str) -> None:
        nonlocal printed_any, printed_newline
        if not text:
            return
        if printed_newline:
            print("助手：", end="", flush=True)
            printed_newline = False
        print(text, end="", flush=True)
        printed_any = True

    payload: object = {
        "messages": [{"role": "user", "content": question}]
    }

    # 一旦确认流式不可用，本轮后续都走 invoke。
    stream_broken = False

    # 本轮的确认状态。**每轮重置** —— 用户同意一次改 A 文件，
    # 不代表下次改 B 文件也可以不问。
    approval = ApprovalState()

    while True:
        try:
            if stream_broken:
                result = agent.invoke(
                    payload, config=config, context=context)
                if not printed_any and result:
                    content = result["messages"][-1].content
                    if content:
                        print(content)
                        printed_any = True
            else:
                for chunk, _meta in agent.stream(
                    payload,
                    config=config,
                    context=context,
                    stream_mode="messages",
                ):
                    mtype = getattr(chunk, "type", "")

                    if mtype in ("ai", "AIMessageChunk", "assistant"):
                        for tc in (getattr(chunk, "tool_calls", None) or []):
                            name = tc.get("name") or ""
                            if not name:
                                continue
                            args = tc.get("args") or {}
                            hint = _tool_hint(name, args)
                            if not printed_newline:
                                print()
                                printed_newline = True
                            print(f"  → {name}{hint}")
                        text = chunk.content
                        if isinstance(text, str):
                            _emit(text)

                    elif mtype in ("tool", "ToolMessage"):
                        name = getattr(chunk, "name", "") or ""
                        body = str(getattr(chunk, "content", "") or "")
                        status = "失败" if _looks_like_failure(body) else "完成"
                        if not printed_newline:
                            print()
                            printed_newline = True
                        label = f"{name} " if name else ""
                        print(f"  ← {label}{status}（{len(body)} 字符）")

            if printed_any and not printed_newline:
                print()
                printed_newline = True

        except Exception as stream_exc:  # noqa: BLE001
            if printed_any or not _is_streaming_unsupported(stream_exc):
                if not printed_newline:
                    print()
                raise

            if not printed_newline:
                print()
            stream_broken = True

            # 流式失败可能已污染 state。用 None 表示「从当前状态继续」，
            # 避免重复提交用户消息。若 state 里连 human 都还没有，
            # 说明失败发生在最开始，这时才需要重新提交 payload。
            state_now = agent.get_state(config)
            msgs_now = state_now.values.get("messages") or []
            has_human = any(getattr(m, "type", "") == "human" for m in msgs_now)
            payload = None if has_human else {
                "messages": [{"role": "user", "content": question}]
            }
            continue

        # 图被挂起 → 有工具在等确认
        state = agent.get_state(config)
        if not state.next:
            return

        approved = _ask_approval(state, approval)
        if approved is None:
            print("  [已拒绝，模型会收到拒绝原因]")
            payload = Command(resume={"decisions": [_reject_decision(state)]})
        else:
            payload = Command(resume={"decisions": approved})
        printed_newline = True


def _is_streaming_unsupported(exc: Exception) -> bool:
    """判断异常是否表示「这个 provider 不支持流式」。

    只有这类异常才值得退回一次性 invoke。其他异常（鉴权失败、超时、
    模型报错）必须原样抛出 —— 否则会被重试一次，真实原因被掩盖。

    判断依据：错误消息里出现 streaming 相关的关键词。
    保守起见，默认返回 False（即「不退回」），宁可让错误暴露。
    """
    text = f"{type(exc).__name__} {exc}".lower()
    markers = (
        "stream", "streaming", "not support", "unsupported",
        "not implemented", "does not support",
    )
    return any(m in text for m in markers)


def _pending_writes(state) -> list[dict]:
    """从挂起状态里取出待确认的工具调用。"""
    out: list[dict] = []
    try:
        for task in (state.tasks or ()):
            for intr in (getattr(task, "interrupts", ()) or ()):
                value = getattr(intr, "value", None) or {}
                for req in (value.get("action_requests") or ()):
                    out.append(req)
    except Exception:
        pass
    return out


class ApprovalState:
    """本轮任务的确认状态（跨多次中断存活）。

    为什么要这个：一个任务可能连续改 5 个文件，每次都问一遍
    「放行？」很烦。用户应该说一次「这些我都同意」。

    三种模式：
      ask     每次都问（默认）
      all     本次任务内全部放行（用户选了「全部同意」）
      none    本次任务内全部拒绝（用户选了「全部拒绝」）

    **作用域是「本轮任务」**：每次 `_run_turn_streaming` 开始时重置，
    不会跨问题延续 —— 否则用户同意了一次改 A 文件，
    下次让它改 B 文件也会被静默放行，那是危险的。
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.mode = "ask"
        self.count = 0

    @property
    def auto_approve(self) -> bool:
        return self.mode == "all"

    @property
    def auto_reject(self) -> bool:
        return self.mode == "none"


def _ask_approval(state, approval: ApprovalState) -> list[dict] | None:
    """展示待确认的写操作，问用户是否放行。

    返回 decisions 列表；用户拒绝时返回 None。

    `approval` 记录本轮任务的选择：用户选「全部同意」后，
    后续中断不再询问。
    """
    pending = _pending_writes(state)
    if not pending:
        # 拿不到结构化信息时，退回「一律放行」而不是卡死
        return [{"type": "approve"}]

    # 本轮已选择「全部同意 / 全部拒绝」→ 不再问
    if approval.auto_approve:
        approval.count += len(pending)
        print(f"  [已按「本轮全部同意」放行 {len(pending)} 个操作]")
        return [{"type": "approve"} for _ in pending]
    if approval.auto_reject:
        approval.count += len(pending)
        print(f"  [已按「本轮全部拒绝」拒绝 {len(pending)} 个操作]")
        return None

    print()
    print("─" * 60)
    print("以下操作需要确认：")
    for i, req in enumerate(pending, 1):
        name = req.get("name") or "?"
        args = req.get("args") or {}
        desc = req.get("description") or ""
        print(f"\n  [{i}] {name}  {_tool_hint(name, args).strip()}")
        if desc:
            print(f"      {desc}")
        # 写文件时把内容预览出来 —— 这是确认的意义所在
        for key in ("content", "new", "message"):
            body = args.get(key)
            if isinstance(body, str) and body:
                preview = body if len(body) <= 600 else body[:600] + "…"
                print("      --- 预览 ---")
                for line in preview.splitlines()[:20]:
                    print(f"      | {line}")
                break
    print("─" * 60)

    prompt = ("放行？[y=同意 / n=拒绝 / a=本轮全部同意 / "
              "x=本轮全部拒绝] ")
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n[已取消]")
        return None

    if answer in ("n", "no", "拒绝"):
        return None
    if answer in ("a", "all", "全部同意"):
        approval.mode = "all"
        approval.count += len(pending)
        print(f"  [本轮后续 {len(pending)} 个及之后的操作都不再询问]")
        return [{"type": "approve"} for _ in pending]
    if answer in ("x", "none", "全部拒绝"):
        approval.mode = "none"
        approval.count += len(pending)
        return None

    approval.count += len(pending)
    return [{"type": "approve"} for _ in pending]


def _reject_decision(state) -> dict:
    pending = _pending_writes(state)
    reason = "用户拒绝了这次写操作。请说明你打算改什么，或换个方式。"
    if pending:
        return {"type": "reject", "reason": reason}
    return {"type": "reject", "reason": reason}


def _tool_hint(name: str, args: dict) -> str:
    """给工具调用生成一行参数提示（只取最关键的字段）。"""
    if not isinstance(args, dict):
        return ""
    for key in ("path", "command", "pattern", "text", "key"):
        value = args.get(key)
        if value:
            text = " ".join(str(value).split())
            return f" {text[:60]}"
    return ""


def _looks_like_failure(text: str) -> bool:
    low = str(text or "").lower()
    return any(p in low for p in
               ("error", "err!", "exception", "traceback", "失败", "拒绝"))


if __name__ == "__main__":
    main()
