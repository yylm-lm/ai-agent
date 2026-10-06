from openai import OpenAI
import json

client = OpenAI(
    api_key="sk-389b062def1843c4b329d617ed7eae5c",
    base_url="https://api.deepseek.com",
)
tools=[
    {
        "type": "function",
        "function": {
            "name":"get_weather",
            "description":"获取天气信息",
            "parameters":{
                "type": "object",
                "properties":{
                    "city":{
                        "type": "string",
                        "description":"要查询的城市名称"
                    }
                },
                "required":["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name":"calculator",
            "description":"对两个数进行加减乘除运算",
            "parameters":{
                "type": "object",
                "properties":{
                    "a":{
                        "type": "number",
                        "description":"第一个数"
                    },
                    "b":{
                        "type": "number",
                        "description":"第二个数"
                    },
                    "op":{
                        "type": "string",
                        "description":"运算符",
                        "enum":["+","-","*","/"]
                    }
                },
                "required":["a","b","op"]
            }
        }
    },
]





def get_weather(city):
    return f"城市{city}的天气是晴天"

def calculator(a:int,b:int,op:str):
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    elif op == "/":
        return a / b
    else:
        return "不支持的运算符"

tools_map = {
    "get_weather": get_weather,
    "calculator": calculator,
}


def build_tool_messages(tool_calls) -> list[dict]:
    """先把本轮所有 tool_calls 都执行完，再一次性回传给模型。"""
    tool_messages = []
    for tool_call in tool_calls:
        name = tool_call.function.name
        arg = json.loads(tool_call.function.arguments)
        if name in tools_map:
            result = tools_map[name](**arg)
        else:
            result = f"未知工具: {name}"
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            }
        )
    return tool_messages


def main() -> None:
    messages = [
        {
            "role": "system",
            "content": "你是一个ai小助手。",
        }
    ]
    while True:
        question = input("请输入问题:")
        if question == "退出":
            print(messages)
            break

        messages.append(
            {
                "role": "user",
                "content": question,
            }
        )
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            tools=tools,
        )

        while response.choices[0].message.tool_calls:
            message = response.choices[0].message
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        tool_call.model_dump() for tool_call in message.tool_calls
                    ],
                }
            )
            # 必须先回齐所有 tool 结果，再发起下一次请求
            messages.extend(build_tool_messages(message.tool_calls))
            response = client.chat.completions.create(
                model="deepseek-flash",
                messages=messages,
                tools=tools,
            )

        response_content = response.choices[0].message.content
        messages.append(
            {
                "role": "assistant",
                "content": response_content,
            }
        )
        print(response_content)


if __name__ == "__main__":
    main()
