from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ToolErrorMiddleware,
    wrap_model_call,
)
from langchain_core.messages import SystemMessage
import sqlite3
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from dotenv import load_dotenv

from langgraph.prebuilt import ToolRuntime

from context_manager import ContextManager

load_dotenv()

MEMORY_CATEGORIES = ("profile", "preference", "project", "knowledge")

context_manager = ContextManager(keep_turns=6, max_related_per_category=5)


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


class MemoryStore:

    def __init__(self, db_path="agent.db"):
        self.conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
        )
        self._ensure_schema()
        self.conn.commit()

    def _table_columns(self, table: str) -> set[str]:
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
        self.conn.close()


memory_store = MemoryStore()


@wrap_model_call
def apply_context_manager(request, handler):
    """ContextManager.prepare：裁剪视图 + 召回 + 组装 system（不改 Checkpoint）。"""
    source_messages = request.state.get("messages") or request.messages
    prepared = context_manager.prepare(
        source_messages,
        request.runtime.context.user_id,
        memory_store,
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
        """保存或更新当前用户的长期记忆（支持版本，不覆盖历史）。

        category 必须是以下之一：
        - profile: 用户画像，如 tech_stack、职业、姓名
        - preference: 偏好，如 learning_style
        - project: 项目状态，如 agent_mvp_status
        - knowledge: 知识沉淀，如 spring_issue_001 的根因与解决步骤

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

    agent = create_agent(
        model=model,
        tools=[
            get_weather,
            calculator,
            *memory_tools,
        ],
        middleware=[
            apply_context_manager,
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
