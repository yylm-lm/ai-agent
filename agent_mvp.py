from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
import sqlite3
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from dotenv import load_dotenv

from langgraph.prebuilt import ToolRuntime

load_dotenv()

MEMORY_CATEGORIES = ("profile", "preference", "project", "knowledge")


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
            check_same_thread=False
        )

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                user_id TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'knowledge',
                updated_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (user_id, memory_key)
            )
        """)
        self._migrate_columns()
        self.conn.commit()

    def _migrate_columns(self):
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(memories)")
        }
        if "category" not in columns:
            self.conn.execute(
                "ALTER TABLE memories "
                "ADD COLUMN category TEXT NOT NULL DEFAULT 'knowledge'"
            )
        if "updated_at" not in columns:
            self.conn.execute(
                "ALTER TABLE memories "
                "ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''"
            )

    def save(
        self,
        user_id: str,
        key: str,
        value: str,
        category: str = "knowledge",
    ):
        if category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"无效 category: {category}，"
                f"可选值: {', '.join(MEMORY_CATEGORIES)}"
            )

        updated_at = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO memories
            (user_id, memory_key, memory_value, category, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, key, value, category, updated_at),
        )
        self.conn.commit()

    def get(self, user_id: str, category: str | None = None):
        if category is not None and category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"无效 category: {category}，"
                f"可选值: {', '.join(MEMORY_CATEGORIES)}"
            )

        if category is None:
            rows = self.conn.execute(
                """
                SELECT memory_key, memory_value, category, updated_at
                FROM memories
                WHERE user_id = ?
                ORDER BY updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT memory_key, memory_value, category, updated_at
                FROM memories
                WHERE user_id = ? AND category = ?
                ORDER BY updated_at DESC
                """,
                (user_id, category),
            ).fetchall()

        return [
            {
                "key": key,
                "value": value,
                "category": category_value,
                "updated_at": updated_at,
            }
            for key, value, category_value, updated_at in rows
        ]

    def close(self):
        self.conn.close()


memory_store = MemoryStore()


def create_memory_tools():

    @tool
    def save_memory(
        key: str,
        value: str,
        category: str,
        runtime: ToolRuntime[Context],
    ) -> str:
        """保存当前用户的长期记忆。

        category 必须是以下之一：
        - profile: 用户画像，如 tech_stack、职业、姓名
        - preference: 偏好，如 learning_style
        - project: 项目状态，如 agent_mvp_status
        - knowledge: 知识沉淀，如 spring_issue_001 的根因与解决步骤
        """
        user_id = runtime.context.user_id
        try:
            memory_store.save(user_id, key, value, category)
        except ValueError as exc:
            return str(exc)

        return f"已保存记忆：[{category}] {key} = {value}"

    @tool
    def get_memory(
        runtime: ToolRuntime[Context],
        category: str = "",
    ) -> str:
        """获取当前用户的长期记忆。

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

    return [save_memory, get_memory]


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
        system_prompt="""
你是一个 AI 小助手。

当用户明确提供值得长期保存的信息时，
可以调用 save_memory 保存，并正确填写 category：
- profile：用户画像（如 tech_stack=Java、Spring Boot）
- preference：偏好（如 learning_style=希望理解原理，不只复制代码）
- project：项目状态（如 agent_mvp_status=已接入 SQLite Checkpointer）
- knowledge：知识沉淀（如 spring_issue_001=某个问题的根因与解决步骤）

当需要了解用户过去保存的信息时，
可以调用 get_memory 查询；
若只要某一类，传入对应 category，否则留空查全部。

不要保存一次性、临时性的信息。
""",
        checkpointer=checkpointer,
        context_schema=Context,
    )

    config = {
        "configurable": {
            "thread_id": session_id,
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
