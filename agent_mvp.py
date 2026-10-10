from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
import os
from dataclasses import dataclass
from dotenv import load_dotenv

from langgraph.prebuilt import ToolRuntime

load_dotenv()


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
                PRIMARY KEY (user_id, memory_key)
            )
        """)

        self.conn.commit()

    def save(self, user_id: str, key: str, value: str):
        self.conn.execute("""
            INSERT OR REPLACE INTO memories
            (user_id, memory_key, memory_value)
            VALUES (?, ?, ?)
        """, (user_id, key, value))

        self.conn.commit()

    def get(self, user_id: str):
        rows = self.conn.execute("""
            SELECT memory_key, memory_value
            FROM memories
            WHERE user_id = ?
        """, (user_id,)).fetchall()

        return {
            key: value
            for key, value in rows
        }
memory_store = MemoryStore()


def create_memory_tools():

    @tool
    def save_memory(key: str, value: str, runtime: ToolRuntime[Context]) -> str:
        """保存当前用户的长期记忆，例如姓名、职业、技术栈、偏好等信息。"""
        user_id = runtime.context.user_id
        memory_store.save(user_id, key, value)

        return f"已保存记忆：{key} = {value}"

    @tool
    def get_memory(runtime: ToolRuntime[Context]) -> str:
        """获取当前用户保存的长期记忆。"""
        user_id = runtime.context.user_id
        memories = memory_store.get(user_id)

        if not memories:
            return "该用户暂无长期记忆"

        return str(memories)

    return [save_memory, get_memory]


model = ChatOpenAI(
    model="deepseek-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)



conn = sqlite3.connect(
    "agent.db",
    check_same_thread=False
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
        *memory_tools
    ],
    system_prompt="""
你是一个 AI 小助手。

当用户明确提供值得长期保存的信息时，
可以调用 save_memory 保存。

当需要了解用户过去保存的信息时，
可以调用 get_memory 查询。

不要保存一次性、临时性的信息。
""",
    checkpointer=checkpointer,
    context_schema=Context
)



config = {
    "configurable": {
        "thread_id": session_id
    }
}

context = Context(
    user_id=user_id
)


while True:

    question = input("请输入问题：")

    if question == "退出":
        break

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        },
        config=config,
        context=context
    )
    messages = result["messages"]

    print(f"当前返回的消息数量：{len(messages)}")

    for i, message in enumerate(messages):
        print(
            i,
            message.type,
            str(message.content)[:100]
        )

    print(result["messages"][-1].content)