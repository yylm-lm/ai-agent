import json
import os
from openai import OpenAI

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "要查询的城市名称",
                    }
                },
                "required": ["city"],
            },
        },
    }
]


def get_weather(city: str) -> str:
    return f"{city}今天晴天"


def run_tool_call(tool_call) -> dict:
    tool_name = tool_call.function.name
    tool_args = json.loads(tool_call.function.arguments)

    if tool_name == "get_weather":
        city = tool_args.get("city")
        result = get_weather(city)
    else:
        result = f"未知工具: {tool_name}"

    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result,
    }


def main() -> None:
    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
    )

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
        message = response.choices[0].message
        messages.append(message)

        if message.tool_calls:
            for tool_call in message.tool_calls:
                print(f"工具名称: {tool_call.function.name}")
                print(f"工具参数: {tool_call.function.arguments}")
                tool_message = run_tool_call(tool_call)
                print(f"工具结果: {tool_message['content']}")
                messages.append(tool_message)

            response = client.chat.completions.create(
                model="deepseek-flash",
                messages=messages,
                tools=tools,
            )
            message = response.choices[0].message
            messages.append(message)

        print(message.content or "")


if __name__ == "__main__":
    main()
