from openai import OpenAI
import json

# 创建客户端连接
client = OpenAI(
    api_key="sk-389b062def1843c4b329d617ed7eae5c",
    base_url="https://api.deepseek.com",
)

# 定义工具属性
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



# 定义工具调用的函数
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


class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register(self,func,name,schema):
        self.tools[name] = {
            "func": func,
            "schema": schema
        }
    def get(self,name):
        return self.tools.get(name)

register = ToolRegistry()

register.register(
    get_weather,
    "get_weather",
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
    })
register.register(
    calculator,
    "calculator",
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
    }
)
# 定义工具列表
# tools_map = {
#     "get_weather": get_weather,
#     "calculator": calculator
# }


# 系统提示词
messages=[
    {
        "role": "system",
        "content": "你是一个ai小助手。"
    }
]
class ToolExecute:
    def __init__(self,register):
        self.register = register
    def execute(self,tool_calls):
        results = []

        for tool_call in tool_calls:
            name = tool_call.function.name
            tool = self.register.get(name)
            if tool is None:
                result = f"工具 {name} 不存在"
            else:
                arg = json.loads(tool_call.function.arguments)
                func = tool["func"]
                result = func(**arg)
            results.append({
                "role":"tool",
                "tool_call_id":tool_call.id,
                "content":str(result)
            })
        return results

# 批量处理工具调用
# def execute_tools(tool_calls):
#     results = []
#     for tool_call in tool_calls:
#         name = tool_call.function.name
#         arg = json.loads(tool_call.function.arguments)
                            
#         if name in tools_map:
#             func = tools_map[name]
#             result = func(**arg)
#         else:
#             result = f"工具 {name} 不存在"
#         results.append({
#             "role":"tool",
#             "tool_call_id":tool_call.id,
#             "content":str(result)
#         })
#     return results
execute = ToolExecute(register)

# agent loop
while True:
    question = input("请输入问题:")
    if question != "退出":
        messages.append({
            "role": "user",
            "content": question
        })
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            tools=tools
        )
        while True:
            if response.choices[0].message.tool_calls:
                messages.append(
                        {
                            "role": "assistant",
                            "content": response.choices[0].message.content,
                            "tool_calls": [
                                tool_call.model_dump()
                                for tool_call in response.choices[0].message.tool_calls
                            ]
                        }
                    )
                tool_calls = response.choices[0].message.tool_calls

                messages.extend(execute.execute(tool_calls))

                response = client.chat.completions.create(
                                model="deepseek-flash",
                                messages=messages,
                                tools=tools
                            )
            else:
                break
            
        response_content = response.choices[0].message.content
        messages.append({
            "role": "assistant",
            "content": response_content
        })
        print(response_content)
    else:
        print(messages)
        exit()
        