"""离线假 LLM 服务：一个 OpenAI 兼容的本地 HTTP 端点（仅测试用）。

为什么需要它
------------
桌面 app（server.py + web）的评估必须**不依赖真实 API**：
评测集的硬性要求是「不联网、几秒跑完」（evals/README.md），
而真实 DeepSeek 一次调用要几秒到几十秒，还可能抖动。

用它替代真实模型后，评估驱动的是**完全真实的代码路径**：
真 server.py、真 FastAPI、真 SSE、真 HumanInTheLoop 中断/恢复，
只有 LLM 这一层是脚本化的 —— 比单元测试更接近用户实际操作。

支持的行为
----------
- ``/chat/completions``：SSE 流式（逐 token 吐）与非流式两种
- ``/models``：返回模型列表（供「测试连接」探测）
- 脚本化回复：按顺序吐出预设的 AIMessage（含 tool_calls）
- 注入错误：连接拒绝 / 401 / 500，用于测错误路径与重试

不实现的部分（刻意）：embeddings、function calling 的并行多调用、
usage 统计 —— 评估用不到，缺了它们 langchain 也照样走 chat 路径。
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _sse_chunk(delta: dict, finish: str | None = None) -> str:
    payload = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish,
        }],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class FakeLLM:
    """可编程的假 LLM。测试里先 push 剧本，再启动服务。

    剧本项是一个 dict：
      {"text": "你好"}                        → 纯文本回复
      {"tool_call": {"name":..., "args":...}} → 要发起的工具调用
      {"text": "...", "tool_call": {...}}     → 先说话再调工具
      {"error": "connect"}                    → 这一次连接直接挂（测重试）
      {"error": "401"}                        → 返回 401（测鉴权提示）
    """

    def __init__(self) -> None:
        self.script: list[dict] = []
        self.lock = threading.Lock()
        self.requests: list[dict] = []      # 收到的请求体（供断言）
        # 控制行为：每次请求递减；>0 时先拒绝连接 N 次再正常
        self.drop_connects = 0
        # 每个字符之间的延迟（秒）。默认 0；取消类测试设大一些，
        # 否则本地回包比 cancel 请求还快，根本测不到「运行中」。
        self.char_delay = 0.0

    def push(self, item: dict) -> "FakeLLM":
        with self.lock:
            self.script.append(item)
        return self


class _Handler(BaseHTTPRequestHandler):
    server_version = "FakeOpenAI/1.0"

    def log_message(self, *args) -> None:  # 静音，评估输出保持干净
        pass

    @property
    def fake(self) -> FakeLLM:
        return self.server.fake  # type: ignore[attr-defined]

    def _json(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _drop(self) -> None:
        # 模拟连接层故障：直接关掉连接，客户端会看到 Connection error
        try:
            self.connection.shutdown(1)
            self.connection.close()
        except OSError:
            pass

    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self._json(200, {"object": "list", "data": [
                {"id": "fake-chat"}, {"id": "fake-mini"}]})
            return
        self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self) -> None:
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json(404, {"error": {"message": "no route"}})
            return

        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with self.fake.lock:
            self.fake.requests.append(body)
            if self.fake.drop_connects > 0:
                self.fake.drop_connects -= 1
                self._drop()
                return
            item = (self.fake.script or [{}]).pop(0) if self.fake.script else {}

        if item.get("error") == "connect":
            self._drop()
            return
        if item.get("error") == "401":
            # 故意在错误消息里回显 key —— 用来验证服务端会不会把
            # 上游回显的密钥原样传给前端（真实网关确实这么干过）。
            self._json(401, {"error": {"message": (
                "Invalid API key provided: "
                "sk-leaked000000000000000000000000")}})
            return
        if item.get("error") == "500":
            self._json(500, {"error": {"message": "boom"}})
            return
        if item.get("error") == "bad_json":
            # 返回 200 但 body 不是合法 JSON：模拟网关吐了半截 HTML
            # 或截断的响应。客户端解析时会抛 JSONDecodeError。
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices": [{"message": {broken')
            return
        if item.get("error") == "dns":
            # DNS 失败无法在这个本地 server 内模拟（它就在本机），
            # 由评估直接构造对应异常类型来测。这里保留语义占位。
            self._json(500, {"error": {"message": "dns"}})
            return
        if item.get("error") == "slow":
            # 挂着不返回，让客户端超时。用于验证「超时」分支可重试。
            import time as _t
            _t.sleep(float(item.get("delay") or 30))
            self._json(200, {"choices": []})
            return

        text = item.get("text") or ""
        call = item.get("tool_call")

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type",
                             "text/event-stream; charset=utf-8")
            self.end_headers()
            # 逐字符吐，验证前端「流式多段增量」不是靠一次性返回蒙混的；
            # char_delay 让长回复足够慢，供取消/并发测试制造「运行中」状态
            for ch in text:
                self.wfile.write(_sse_chunk(
                    {"content": ch}).encode("utf-8"))
                self.wfile.flush()
                delay = self.fake.char_delay
                if delay > 0:
                    time.sleep(delay)
            if call:
                # tool_calls 必须带 index 与 id，langchain 才能拼回完整调用
                self.wfile.write(_sse_chunk({"tool_calls": [{
                    "index": 0, "id": call.get("id", "call_fake_1"),
                    "type": "function",
                    "function": {"name": call["name"],
                                 "arguments": json.dumps(
                                     call.get("args") or {},
                                     ensure_ascii=False)},
                }]}).encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(_sse_chunk({}, finish="stop").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message: dict = {"role": "assistant", "content": text}
            if call:
                message["tool_calls"] = [{
                    "id": call.get("id", "call_fake_1"),
                    "type": "function",
                    "function": {"name": call["name"],
                                 "arguments": json.dumps(
                                     call.get("args") or {},
                                     ensure_ascii=False)},
                }]
            self._json(200, {
                "id": "chatcmpl-fake", "object": "chat.completion",
                "created": 0, "model": body.get("model") or "fake",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if call else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          "total_tokens": 2},
            })


def start_fake_llm() -> tuple[FakeLLM, str, ThreadingHTTPServer]:
    """在随机端口起服务，返回 (fake, base_url, server)。用完调 server.shutdown()。"""
    fake = FakeLLM()

    class _Server(ThreadingHTTPServer):
        daemon_threads = True

    server = _Server(("127.0.0.1", 0), _Handler)
    server.fake = fake  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    return fake, base, server
