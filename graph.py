from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    message: str


# 第一个节点：负责判断
def check(state: State):
    return state


# 条件函数：决定下一步走哪个节点
def route(state: State):
    if "天气" in state["message"]:
        return "weather"
    else:
        return "normal"


# 分支 1
def weather(state: State):
    return {
        "message": state["message"] + " → 查询天气"
    }


# 分支 2
def normal(state: State):
    return {
        "message": state["message"] + " → 普通处理"
    }


# 创建 Graph
builder = StateGraph(State)

# 注册节点
builder.add_node("check", check)
builder.add_node("weather", weather)
builder.add_node("normal", normal)

# START → check
builder.add_edge(START, "check")

# check → 根据 route() 的结果决定去哪
builder.add_conditional_edges(
    "check",
    route,
    {
        "weather": "weather",
        "normal": "normal"
    }
)

# 两个分支最后都结束
builder.add_edge("weather", END)
builder.add_edge("normal", END)

# 编译
graph = builder.compile()


# 测试
result = graph.invoke({
    "message": "北京天气怎么样"
})

print(result)
