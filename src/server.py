"""本地 HTTP 后端：把 agent_mvp 的能力暴露给浏览器前端。

设计取舍
--------
1. **单用户、本机**：不做登录、不做多租户。API key 只存在本机。
2. **SSE 而不是 WebSocket**：模型输出是单向流，SSE 用普通 HTTP 就能跑；
   需要确认时本轮直接结束，前端再 POST 续跑，协议简单不易错。
3. **同一时刻只跑一轮**：checkpoint / 冷存储 / 记忆共用一个 SQLite 连接，
   并发会互相踩。第二个请求收到 409 比数据错乱好。
4. **数据位置沿用 CLI 的约定**（`workspace/.agent_data/`），
   但 **settings.json 放在 `%LOCALAPPDATA%/AgentDesk/`** ——
   它含 API key，不能落进用户可能提交的 git 仓库。
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# bootstrap 必须在本地 import 之前：它把 `src/` 挂到 path 上并注册旧模块名
from paths import bootstrap  # noqa: E402

bootstrap()

import app_settings  # noqa: E402


def _resource_dir() -> str:
    """静态资源根目录：源码运行用本文件目录，打包成 exe 后用解包目录。

    PyInstaller onedir 模式下，datas 里的 `web/` 会被放到 `_internal/web`
    （新版 bootloader）或 exe 同级的 `web`。三个位置都试一遍，
    打包与源码两种运行方式共用一套查找逻辑。
    """
    candidates = []
    meipass = getattr(sys, "_MEIPASS", "")
    if meipass:
        candidates.append(meipass)
    # 源码运行：本文件在 `src/`，而 `web/` 在项目根
    candidates.append(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(here)
    # onedir: exe 在根目录，资源在 _internal
    candidates.append(os.path.join(here, "_internal"))
    candidates.append(os.path.dirname(os.path.abspath(sys.executable)))
    for base in candidates:
        if os.path.isdir(os.path.join(base, "web")):
            return base
    return here


BASE_DIR = _resource_dir()
WEB_DIR = os.path.join(BASE_DIR, "web")

# 本机单用户：所有会话同一个 user_id，长期记忆才能跨会话生效。
LOCAL_USER_ID = "local"

MAX_MESSAGE_CHARS = 20_000

app = FastAPI(title="Agent Desk", docs_url=None, redoc_url=None)


# ---------------------------------------------------------------------------
# 运行时：一次配置对应一个 agent，配置变了就重建
# ---------------------------------------------------------------------------


class Runtime:
    """模型 + 工具 + 三个存储，绑定到一个工作区。"""

    def __init__(self, settings: dict):
        self.settings = dict(settings)
        self.workspace = settings["workspace"]
        self.health: dict = {"semantic": False, "rerank": False,
                             "last_error": "冷存储已关闭"}
        self.tools: list = []
        self.data_dir_note = ""
        self._agent = None
        self._ctx = None
        self._saver = None

    # ---- 数据目录 ----
    @property
    def data_dir(self) -> str:
        """运行数据目录：优先工作区下的 `.agent_data/`。

        **写不进去时不能直接 500**：用户可能选了一个只读目录
        （网络盘、Program Files、别人给的只读共享）。
        实测打包版在只读工作区里 `makedirs` 抛 PermissionError，
        整个 /api/health 直接 500，界面表现为「页面打开了但什么都点不动」。

        兜底顺序：工作区 → 用户数据目录下的 `workspaces/<hash>`。
        后者保证 app 至少能启动，并且换工作区不会互相串数据。
        """
        primary = os.path.join(self.workspace, ".agent_data")
        try:
            os.makedirs(primary, exist_ok=True)
            probe = os.path.join(primary, ".write_test")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
            return primary
        except OSError as exc:
            import hashlib

            digest = hashlib.sha1(
                self.workspace.encode("utf-8", "replace")).hexdigest()[:12]
            fallback = os.path.join(app_settings.data_dir(), "workspaces",
                                    digest)
            os.makedirs(fallback, exist_ok=True)
            self.data_dir_note = (
                f"工作区不可写（{type(exc).__name__}），运行数据改存到 "
                f"{fallback}。历史与记忆仍会保留，但不跟着工作区走。")
            return fallback

    def data_path(self, name: str) -> str:
        return os.path.join(self.data_dir, name)

    # ---- 构建 ----
    def build(self) -> None:
        import agent_mvp
        import context_manager as cm_module
        import tools_fs

        # 1. 切工作区（必须在建工具之前）。
        tools_fs.set_workspace_root(self.workspace)
        os.environ["AGENT_WORKSPACE"] = self.workspace
        os.environ["AGENT_ENABLE_RERANK"] = (
            "1" if self.settings.get("enable_rerank") else "0"
        )
        self._agent_mvp = agent_mvp

        # 2. 长期记忆重新绑定到新工作区的数据目录。
        #    agent_mvp 在 import 时就建了 memory_store，切工作区不会自动改它，
        #    这里显式换掉；create_memory_tools 内部的工具读的是模块全局变量。
        agent_mvp.memory_store = agent_mvp.MemoryStore(
            self.data_path("agent.db"))

        from cold_store import ColdStore

        cold_store = None
        if self.settings.get("enable_cold_store"):
            cold_store = ColdStore(self.data_path("cold.db"))
            self.health = cold_store.health()

        from rolling_state import RollingStateStore

        rolling = RollingStateStore(self.data_path("rolling.db"))

        # 3. 模型：任意 OpenAI 兼容端点（DeepSeek / OpenAI / Ollama / 网关）。
        #
        # `max_retries` 只覆盖 HTTP 状态错误，**不覆盖连接层错误**。
        # 实测：一次连接抖动会让整轮直接失败，用户看到 "Connection error."
        # 这种无法理解的报错。所以这里额外包一层「仅在还没吐任何内容时
        # 自动重试一次」，见 `_run` 里的 note——重试逻辑留在那边，
        # 因为只有它知道「有没有已经发给用户的内容」。
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model=self.settings["model"],
            api_key=self.settings["api_key"],
            base_url=self.settings["base_url"],
            timeout=120,
            max_retries=2,
        )

        # 4. 上下文预算从模型窗口推导，不写死（见 agent.md 第 16 条）。
        window = int(self.settings.get("context_window") or 0) or 1_048_576
        budget = int(window * 0.8)
        agent_mvp.context_manager = cm_module.ContextManager(
            max_related_per_category=5,
            context_window_tokens=window,
            summarize_at_tokens=budget,
            hot_window_tokens=budget,
        )
        # 模块级 context_manager 是 CLI 用的那份，保持同步，
        # 否则「主程序走 token 预算」的评估会看到旧值。
        cm_module.context_manager = agent_mvp.context_manager

        # 5. 工具：必须显式传工作区，否则 shell 跑在安装目录。
        coding_tools = agent_mvp.create_coding_tools(workspace=self.workspace)
        memory_tools = agent_mvp.create_memory_tools()

        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(self.data_path("agent.db"),
                               check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        self._saver = saver

        from langchain.agents import create_agent
        from langchain.agents.middleware import (
            HumanInTheLoopMiddleware,
            ToolErrorMiddleware,
        )

        self.tools = [
            agent_mvp.get_weather,
            agent_mvp.calculator,
            *memory_tools,
            agent_mvp.record_decision,
            agent_mvp.write_todos,
            *coding_tools,
        ]
        self._agent = create_agent(
            model=model,
            tools=self.tools,
            middleware=[
                *agent_mvp._build_apply_context_manager(
                    model,
                    cold_store=cold_store,
                    rolling_state_store=rolling,
                ),
                HumanInTheLoopMiddleware(interrupt_on=agent_mvp.CONFIRM_TOOLS),
                ToolErrorMiddleware(on_error=agent_mvp.on_tool_error),
            ],
            checkpointer=saver,
            context_schema=agent_mvp.Context,
        )
        self._ctx = agent_mvp.Context(user_id=LOCAL_USER_ID)

    # ---- 访问器 ----
    @property
    def agent(self):
        return self._agent

    @property
    def ctx(self):
        return self._ctx

    def config(self, session_id: str) -> dict:
        return {
            "configurable": {"thread_id": f"{LOCAL_USER_ID}:{session_id}"},
            "recursion_limit": int(self.settings.get("max_tool_rounds") or 25),
        }

    def tool_meta(self) -> list[dict]:
        confirm = getattr(self._agent_mvp, "CONFIRM_TOOLS", {})
        out = []
        for t in self.tools:
            doc = (getattr(t, "description", "") or "").strip()
            out.append({
                "name": t.name,
                "description": (doc.splitlines() or [""])[0][:140],
                "needs_approval": bool(confirm.get(t.name)),
            })
        return out


_runtime: Runtime | None = None
_runtime_lock = threading.RLock()

# 单轮状态（锁本体与泄漏自愈逻辑定义在 _start_turn 旁边，见 TURN_STALE_SECONDS）
_turn_state: dict = {"session": "", "cancel": threading.Event()}


def current_settings() -> dict:
    return app_settings.load()


def get_runtime(force: bool = False) -> Runtime:
    """按当前配置取运行时；配置变了（或 force）就重建。"""
    global _runtime
    with _runtime_lock:
        settings = current_settings()
        if _runtime is not None and not force and _runtime.settings == settings:
            return _runtime
        if _runtime is not None and not settings.get("api_key") and force:
            # 用户清空了 key：保留旧运行时会让后续调用继续用旧 key。
            _runtime = None
        if not settings.get("api_key"):
            raise HTTPException(
                status_code=400,
                detail="还没有配置 API key。请先在「设置」里填写模型接口信息。",
            )
        runtime = Runtime(settings)
        runtime.build()
        _runtime = runtime
        return runtime


# ---------------------------------------------------------------------------
# SSE
# ---------------------------------------------------------------------------


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _content_text(chunk) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") in (
                "text", "text_delta", "output_text",
            ):
                parts.append(str(item.get("text") or ""))
    return "".join(parts)


def _hint(name: str, args: dict) -> str:
    try:
        from agent_mvp import _tool_hint

        return _tool_hint(name, args or {}).strip()
    except Exception:
        return ""


def _is_error_text(text: str) -> bool:
    try:
        from agent_mvp import _looks_like_failure

        return bool(_looks_like_failure(text))
    except Exception:
        return False


def _pending(state) -> list[dict]:
    from agent_mvp import _pending_writes

    return _pending_writes(state)


def _decorate(pending: list[dict]) -> list[dict]:
    out = []
    for req in pending:
        name = str(req.get("name") or "?")
        args = req.get("args") or {}
        preview = ""
        for key in ("content", "new", "message"):
            body = args.get(key)
            if isinstance(body, str) and body:
                preview = body if len(body) <= 4000 else body[:4000] + "\n…"
                break
        out.append({
            "name": name,
            "args": args,
            "hint": _hint(name, args),
            "description": req.get("description") or "",
            "preview": preview,
        })
    return out


def _resume(decisions: list[dict]):
    from langgraph.types import Command

    return Command(resume={"decisions": decisions})


def _run(payload, config: dict, ctx, runtime: Runtime):
    """跑一轮，把事件写进队列；中断时发 interrupt 并结束本次流。"""
    events: "queue.Queue" = queue.Queue()
    cancel = _turn_state["cancel"]

    def put(event: str, data) -> None:
        events.put(_sse(event, data))

    def worker() -> None:
        agent = runtime.agent
        stream_broken = False
        emitted: set[str] = set()
        current = payload
        # 连接抖动自动重试：**只在还没跟用户输出过任何内容时**重试。
        # 一旦发了 delta / 工具卡，重试会让屏幕出现重复内容，
        # 而且 state 可能已经推进（重复提交 user 消息 → 400）。
        retried = False
        spoke = False

        def put_spoken(event: str, data) -> None:
            nonlocal spoke
            spoke = True
            put(event, data)

        try:
            while True:
                if cancel.is_set():
                    put("cancelled", {"message": "已取消本轮"})
                    break

                if stream_broken:
                    result = agent.invoke(current, config=config, context=ctx)
                    msgs = (result or {}).get("messages") or []
                    if msgs:
                        text = _content_text(msgs[-1])
                        if text:
                            put_spoken("delta", {"text": text})
                else:
                    try:
                        for mode, chunk in agent.stream(
                            current, config=config, context=ctx,
                            stream_mode=["messages", "updates"],
                        ):
                            if cancel.is_set():
                                break
                            if mode == "messages":
                                _on_message(chunk, put_spoken, emitted)
                            else:
                                _on_update(chunk, put_spoken, emitted)
                    except Exception as exc:  # noqa: BLE001
                        if _is_transient_network(exc) and not spoke \
                                and not retried:
                            # 一个 delta 都没发过 → 安全重试一次。
                            # 这类错误在直连境外 API 时非常常见，
                            # 用户看到的原始报错只有 "Connection error."。
                            retried = True
                            time.sleep(1.5)
                            continue
                        if not _streaming_unsupported(exc):
                            raise
                        # 只有「不支持流式」才退回 invoke，
                        # 否则 401 / 超时会被重试一次，真实原因被掩盖。
                        stream_broken = True
                        continue

                if cancel.is_set():
                    put("cancelled", {"message": "已取消本轮"})
                    break

                state = agent.get_state(config)
                pending = _pending(state)
                if state.next and pending:
                    put("interrupt", {"pending": _decorate(pending)})
                    break
                if state.next and not pending:
                    # 挂起但拿不到结构化信息：按 CLI 的行为一律放行，
                    # 避免前端永远停在「等待确认」。
                    current = _resume([{"type": "approve"}])
                    continue

                put("done", {"message": "本轮完成"})
                break
        except Exception as exc:  # noqa: BLE001
            name = type(exc).__name__
            if "Recursion" in name or "recursion" in str(exc).lower():
                put("error", {"message": (
                    f"达到工具调用上限（{runtime.settings.get('max_tool_rounds')} 轮），"
                    "本轮已停止。历史已保留，建议把任务拆小一点。")})
            elif "401" in str(exc) or "api key" in str(exc).lower():
                put("error", {"message": (
                    "模型接口鉴权失败。请检查设置里的 API key 与 base_url。"),
                    "detail": str(exc)[:500]})
            elif "connect" in str(exc).lower() or _is_transient_network(exc):
                # 网络抖动很常见（尤其在国内直连境外 API），
                # 原始异常只有 "Connection error."，对用户毫无意义。
                # retriable 让前端显示「重试」按钮 —— 免得重新打一遍字。
                put("error", {"message": (
                    "连不上模型接口。检查网络 / base_url，"
                    "或换个中转地址后重试。"),
                    "retriable": True,
                    "detail": str(exc)[:500]})
            elif "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                put("error", {"message": "模型接口超时，稍后可以重试。",
                              "retriable": True,
                              "detail": str(exc)[:500]})
            else:
                put("error", {"message": f"{name}: {exc}",
                              "detail": str(exc)[:800]})
        finally:
            events.put(None)
            # **worker 结束本身就应释放锁**：不能只依赖 generator 的
            # finally —— 客户端断开后 uvicorn 未必 close 那个没人读的
            # 流，实测锁会永久泄漏（刷新页面一次后续全 409）。
            # 重复释放是幂等的（_finish_turn 内部有 locked() 检查）。
            _finish_turn()

    threading.Thread(target=worker, daemon=True).start()

    def generator():
        try:
            while True:
                try:
                    item = events.get(timeout=0.25)
                except queue.Empty:
                    yield ": ping\n\n"  # 心跳，防代理断连
                    continue
                if item is None:
                    break
                yield item
        finally:
            _finish_turn()

    return generator()


def _on_message(chunk, put, emitted: set[str]) -> None:
    """messages 流：只取文本增量。

    **工具参数不在这里发**：流式下 `tool_calls` 的 args 是**分片的 JSON 字符串**
    （逐字符到达），在这一层拿到的 args 永远是空的。完整、已解析的参数
    只出现在 `updates` 流的 model 节点里 —— 见 `_on_update`。
    """
    msg, _meta = chunk if isinstance(chunk, tuple) else (chunk, None)
    mtype = str(getattr(msg, "type", "") or "")

    if mtype in ("ai", "AIMessageChunk", "assistant"):
        text = _content_text(msg)
        if text:
            put("delta", {"text": text})
        return

    if mtype in ("tool", "ToolMessage"):
        _emit_tool_result(msg, put)


def _emit_tool_result(msg, put) -> None:
    body = _content_text(msg)
    put("tool_result", {
        "id": str(getattr(msg, "tool_call_id", "") or ""),
        "name": str(getattr(msg, "name", "") or ""),
        "content": body[:4000],
        "truncated": len(body) > 4000,
        "is_error": _is_error_text(body),
    })


def _on_update(chunk, put, emitted: set[str]) -> None:
    """updates 流：节点跑完时给进度，并在 model 节点发完整工具调用。"""
    if not isinstance(chunk, dict):
        return
    for node, value in chunk.items():
        if node == "__interrupt__":
            continue

        if node == "model" and isinstance(value, dict):
            for msg in (value.get("messages") or []):
                for tc in (getattr(msg, "tool_calls", None) or []):
                    call_id = str(tc.get("id") or "")
                    name = str(tc.get("name") or "")
                    if not call_id or not name or call_id in emitted:
                        continue
                    emitted.add(call_id)
                    args = tc.get("args") or {}
                    put("tool_call", {"id": call_id, "name": name,
                                      "args": args, "hint": _hint(name, args)})
            # 有些情况下工具结果也在同一个更新里（非流式退回路径）
            for msg in (value.get("messages") or []):
                if str(getattr(msg, "type", "")) == "tool":
                    _emit_tool_result(msg, put)

        if node == "tools" and isinstance(value, dict):
            for msg in (value.get("messages") or []):
                if str(getattr(msg, "type", "")) == "tool":
                    _emit_tool_result(msg, put)

        phase = {
            "model": "thinking",
            "tools": "tools",
            "HumanInTheLoopMiddleware.after_model": "approval",
        }.get(node)
        if phase:
            put("status", {"phase": phase})


def _streaming_unsupported(exc: Exception) -> bool:
    from agent_mvp import _is_streaming_unsupported

    return _is_streaming_unsupported(exc)


# 连接层错误：值不值得自动重试一次。
#
# 为什么单独判：`max_retries` 只处理 HTTP 状态错误（429/500 等），
# 连接被重置、DNS 抖动、TLS 握手失败都会直接抛出来。
# 这一类允许多试一次；**鉴权失败、参数错误不重试** —— 重试只会拖时间，
# 还会把真实原因埋掉（这条教训在 agent_mvp 里也写过）。
_TRANSIENT_MARKERS = (
    "connect", "connection", "timeout", "timed out", "temporarily",
    "network", "reset", "eof", "ssl", "dns", "getaddrinfo",
)


def _is_transient_network(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    if "401" in text or "unauthorized" in text or "api key" in text:
        return False
    return any(marker in text for marker in _TRANSIENT_MARKERS)


# 同一时刻只允许一轮；第二个请求直接 409。
TURN_LOCK = threading.Lock()
_turn_state: dict = {"session": "", "cancel": threading.Event()}
# 本轮开始的时间戳。用于「锁泄漏自愈」：客户端断开后 generator 的
# finally 可能永远不执行（uvicorn 不一定会 close 一个没人读的流，
# 实测：刷新页面一次，之后所有请求永远 409，只能重启进程）。
# 兜底：新一轮请求到来时，若上一轮已超过宽限期，视为泄漏并回收。
_turn_started_at: list[float] = [0.0]
TURN_STALE_SECONDS = 600.0   # 10 分钟：远超任何一轮的正常时长


def _start_turn() -> None:
    if TURN_LOCK.locked():
        held = time.time() - _turn_started_at[0]
        if held > TURN_STALE_SECONDS:
            # 泄漏自愈：客户端早没了。取消标记 + 强制释放。
            _turn_state["cancel"].set()
            try:
                TURN_LOCK.release()
            except RuntimeError:
                pass
        else:
            raise HTTPException(
                status_code=409,
                detail="上一轮还在运行。等它结束，或先点「停止」。",
            )
    TURN_LOCK.acquire(blocking=False)
    _turn_started_at[0] = time.time()
    _turn_state["cancel"] = threading.Event()


def _finish_turn() -> None:
    _turn_state["cancel"].clear()
    if TURN_LOCK.locked():
        try:
            TURN_LOCK.release()
        except RuntimeError:
            pass


def _stream(inner, session_id: str) -> StreamingResponse:
    def generator():
        yield from inner

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "X-Session-Id": session_id,
        },
    )


# ---------------------------------------------------------------------------
# 设置
# ---------------------------------------------------------------------------


@app.get("/api/settings")
def get_settings():
    settings = current_settings()
    view = app_settings.public_view(settings)
    try:
        runtime = get_runtime()
        view.update(runtime_ready=True, health=runtime.health,
                    tools=runtime.tool_meta(),
                    data_dir=runtime.data_dir,
                    data_dir_note=runtime.data_dir_note)
    except HTTPException as exc:
        view.update(runtime_ready=False, runtime_error=exc.detail, tools=[])
    except Exception as exc:  # noqa: BLE001 - 构建失败也要能打开设置页
        view.update(runtime_ready=False,
                    runtime_error=f"{type(exc).__name__}: {exc}", tools=[])
    return view


@app.put("/api/settings")
def put_settings(patch: dict):
    try:
        settings = app_settings.save(patch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    global _runtime
    with _runtime_lock:
        _runtime = None
    try:
        runtime = get_runtime()
        return {"ok": True, "settings": app_settings.public_view(settings),
                "health": runtime.health, "tools": runtime.tool_meta()}
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={
            "ok": False, "detail": exc.detail,
            "settings": app_settings.public_view(settings)})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=400, content={
            "ok": False, "detail": f"{type(exc).__name__}: {exc}",
            "settings": app_settings.public_view(settings)})


@app.post("/api/settings/test")
def test_settings(patch: dict | None = None):
    """探测 base_url + key：先列模型，再用最小补全验证真能对话。"""
    import httpx

    base = dict(current_settings())
    patch = patch or {}
    for key in ("base_url", "api_key", "model"):
        if patch.get(key):
            base[key] = patch[key]

    base_url = str(base.get("base_url") or "").rstrip("/")
    api_key = str(base.get("api_key") or "").strip()
    model = str(base.get("model") or "").strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="请先填写 API key")

    models: list[str] = []
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{base_url}/models",
                              headers={"Authorization": f"Bearer {api_key}"})
        if resp.status_code == 401:
            raise HTTPException(status_code=400, detail="API key 无效（401）")
        if resp.status_code >= 400:
            raise HTTPException(
                status_code=400,
                detail=f"接口返回 {resp.status_code}：{resp.text[:200]}")
        data = resp.json()
        models = [str(m.get("id")) for m in (data.get("data") or [])
                  if isinstance(m, dict) and m.get("id")]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400,
            detail=f"连接失败：{type(exc).__name__}: {exc}") from None

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model,
                      "messages": [{"role": "user", "content": "ping"}],
                      "max_tokens": 4},
            )
        if resp.status_code >= 400:
            raise HTTPException(
                status_code=400,
                detail=(f"模型 {model} 调用失败（{resp.status_code}）："
                        f"{resp.text[:200]}"))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400,
            detail=f"补全测试失败：{type(exc).__name__}: {exc}") from None

    return {"ok": True, "models": models, "model": model}


@app.get("/api/fs/dirs")
def list_dirs(path: str = ""):
    """工作区选择器：只列目录，不读文件内容。"""
    target = os.path.abspath(path or os.path.expanduser("~"))
    if not os.path.isdir(target):
        raise HTTPException(status_code=400, detail="不是目录")
    entries = []
    try:
        names = sorted(os.listdir(target))
    except PermissionError:
        raise HTTPException(status_code=403,
                            detail="没有权限读取该目录") from None
    for name in names:
        if name.startswith("."):
            continue
        full = os.path.join(target, name)
        if os.path.isdir(full) and not os.path.islink(full):
            entries.append({"name": name, "path": full})
    parent = os.path.dirname(target.rstrip(os.sep)) or target
    return {"path": target, "parent": parent, "dirs": entries,
            "home": os.path.expanduser("~")}


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


def _session_of(thread_id: str) -> str:
    prefix = f"{LOCAL_USER_ID}:"
    return thread_id[len(prefix):] if thread_id.startswith(prefix) else thread_id


def _hydrate(messages: list) -> list[dict]:
    from context_manager import message_content

    items: list[dict] = []
    by_call: dict[str, dict] = {}
    for msg in messages:
        mtype = str(getattr(msg, "type", "") or "")
        if mtype in ("human", "user"):
            items.append({"kind": "user", "text": message_content(msg)})
        elif mtype in ("ai", "assistant"):
            text = message_content(msg)
            if text.strip():
                items.append({"kind": "assistant", "text": text})
            for tc in (getattr(msg, "tool_calls", None) or []):
                card = {
                    "kind": "tool",
                    "id": str(tc.get("id") or ""),
                    "name": str(tc.get("name") or ""),
                    "args": tc.get("args") or {},
                    "hint": _hint(str(tc.get("name") or ""),
                                  tc.get("args") or {}),
                    # **不放 result 字段**：有没有结果由后面的 ToolMessage 决定。
                    # 先塞一个空字符串会让前端把「还挂着等确认」误画成「已完成」。
                    "awaiting": True,
                    "is_error": False,
                }
                items.append(card)
                by_call[card["id"]] = card
        elif mtype in ("tool", "ToolMessage"):
            cid = str(getattr(msg, "tool_call_id", "") or "")
            body = message_content(msg)
            card = by_call.get(cid)
            if card is None:
                card = {"kind": "tool", "id": cid,
                        "name": str(getattr(msg, "name", "") or ""),
                        "args": {}, "hint": "", "is_error": False}
                items.append(card)
            card.pop("awaiting", None)
            card["result"] = body[:4000]
            card["truncated"] = len(body) > 4000
            card["is_error"] = _is_error_text(body)
    return items


@app.get("/api/sessions")
def list_sessions():
    try:
        runtime = get_runtime()
    except HTTPException:
        return {"sessions": [], "runtime_ready": False}
    except Exception as exc:  # noqa: BLE001
        return {"sessions": [], "runtime_ready": False,
                "error": f"{type(exc).__name__}: {exc}"}

    rows = runtime._saver.conn.execute(
        "SELECT thread_id, MAX(checkpoint_id) FROM checkpoints "
        "WHERE checkpoint_ns = '' GROUP BY thread_id "
        "ORDER BY MAX(checkpoint_id) DESC LIMIT 100"
    ).fetchall()

    sessions = []
    for thread_id, _last in rows:
        sid = _session_of(thread_id)
        try:
            state = runtime.agent.get_state(runtime.config(sid))
            messages = state.values.get("messages") or []
        except Exception:
            continue
        if not messages:
            continue

        # **pending 只表示「真的挂了写操作等确认」。**
        #
        # 不能用 `bool(state.next)`：工具回滚 / 中间节点也可能让 next 非空，
        # 实测重现过「已经完成的会话仍显示待确认」，用户会一直等一个
        # 根本不存在确认框。
        has_pending = bool(state.next) and bool(_pending(state))

        title = ""
        for msg in messages:
            if str(getattr(msg, "type", "")) in ("human", "user"):
                title = str(getattr(msg, "content", "") or "").strip()
                break
        sessions.append({
            "id": sid,
            "title": (title[:60] or "新会话"),
            "messages": len(messages),
            "pending": has_pending,
        })
    return {"sessions": sessions, "runtime_ready": True}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    runtime = get_runtime()
    state = runtime.agent.get_state(runtime.config(session_id))
    return {
        "id": session_id,
        "items": _hydrate(state.values.get("messages") or []),
        "pending": _decorate(_pending(state)) if state.next else [],
        "running": bool(state.next),
    }


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    """删除会话 checkpoint。长期记忆与冷存储保留。"""
    if TURN_LOCK.locked():
        raise HTTPException(status_code=409, detail="有任务在跑，稍后再删")
    runtime = get_runtime()
    thread_id = runtime.config(session_id)["configurable"]["thread_id"]
    conn = runtime._saver.conn
    conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
    conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
    conn.commit()
    return {"ok": True}


# ---------------------------------------------------------------------------
# 对话
# ---------------------------------------------------------------------------


@app.post("/api/chat")
def chat(body: dict):
    session_id = str(body.get("session_id") or "").strip() \
        or uuid.uuid4().hex[:12]
    message = str(body.get("message") or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="消息不能为空")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=400,
                            detail=f"消息过长（上限 {MAX_MESSAGE_CHARS} 字）")

    runtime = get_runtime()

    # **会话还挂着未确认的写操作时，不能直接发新消息。**
    #
    # 实测踩过的真 bug：上一轮在 write_file 处中断（state.next 非空），
    # 此时再追加一条 human 消息继续跑，模型会先看到
    # 「AIMessage 带 tool_calls」却没有对应的 ToolMessage —— 接口直接 400：
    #   An assistant message with 'tool_calls' must be followed by tool messages
    # 正确做法是让用户先处理那个确认（同意/拒绝），或者显式丢弃该中断。
    state = runtime.agent.get_state(runtime.config(session_id))
    if state.next:
        pending = _decorate(_pending(state))
        raise HTTPException(status_code=409, detail={
            "code": "pending_approval",
            "message": "这个会话还有写操作等你确认，请先处理。",
            "pending": pending,
        })

    _start_turn()
    _turn_state["session"] = session_id
    try:
        stream = _run({"messages": [{"role": "user", "content": message}]},
                      runtime.config(session_id), runtime.ctx, runtime)
    except BaseException:
        _finish_turn()
        raise
    return _stream(stream, session_id)


@app.post("/api/approval")
def approval(body: dict):
    session_id = str(body.get("session_id") or "").strip()
    decisions = body.get("decisions")
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id")
    if not isinstance(decisions, list) or not decisions:
        raise HTTPException(status_code=400, detail="decisions 不能为空")
    for d in decisions:
        if not isinstance(d, dict) or d.get("type") not in ("approve", "reject"):
            raise HTTPException(status_code=400,
                                detail="decision 只能是 approve / reject")

    runtime = get_runtime()
    _start_turn()
    _turn_state["session"] = session_id
    try:
        stream = _run(_resume(decisions), runtime.config(session_id),
                      runtime.ctx, runtime)
    except BaseException:
        _finish_turn()
        raise
    return _stream(stream, session_id)


@app.post("/api/cancel")
def cancel():
    event = _turn_state.get("cancel")
    if isinstance(event, threading.Event):
        event.set()
    return {"ok": True, "session": _turn_state.get("session", "")}


@app.post("/api/sessions/{session_id}/discard")
def discard_interrupt(session_id: str):
    """丢弃会话里挂起的写操作（用户不想批，也不想让它继续）。

    做法是**拒绝**这次工具调用并让图跑完：直接改 checkpoint 会绕过
    HumanInTheLoop 的恢复逻辑，state 里会留下「AIMessage 带 tool_calls
    但没有 ToolMessage」的非法状态，下一轮直接 400。
    """
    if TURN_LOCK.locked():
        raise HTTPException(status_code=409, detail="有任务在跑，稍后再试")
    runtime = get_runtime()
    state = runtime.agent.get_state(runtime.config(session_id))
    if not state.next:
        return {"ok": True, "ignored": True}

    pending = _pending(state)
    decisions = [{
        "type": "reject",
        "reason": "用户放弃了这个写操作，不再执行。请简要说明你原本打算做什么。",
    } for _ in pending] or [{"type": "reject", "reason": "用户放弃了这个操作。"}]

    _start_turn()
    _turn_state["session"] = session_id
    try:
        stream = _run(_resume(decisions), runtime.config(session_id),
                      runtime.ctx, runtime)
    except BaseException:
        _finish_turn()
        raise
    return _stream(stream, session_id)


@app.get("/api/health")
def health():
    settings = current_settings()
    try:
        runtime = get_runtime()
        return {"ok": True, "model": settings["model"],
                "base_url": settings["base_url"],
                "workspace": settings["workspace"],
                "health": runtime.health,
                "data_dir": runtime.data_dir,
                "data_dir_note": runtime.data_dir_note,
                "running": TURN_LOCK.locked()}
    except HTTPException as exc:
        return {"ok": False, "error": exc.detail,
                "running": TURN_LOCK.locked()}
    except Exception as exc:  # noqa: BLE001 - 启动失败也要能打开设置页
        return {"ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "running": TURN_LOCK.locked()}


# ---------------------------------------------------------------------------
# 静态页面
# ---------------------------------------------------------------------------

if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/tokens.css")
def tokens_css():
    """设计令牌。页面用 `@import url("./tokens.css")` 引入，
    浏览器会解析成站点根路径，所以必须在这里直接提供 ——
    否则 404，整页退回浏览器默认样式（重设计后实测踩过）。"""
    return _css_file("tokens.css")


@app.get("/base.css")
def base_css():
    return _css_file("base.css")


def _css_file(name: str):
    path = os.path.join(WEB_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"缺少 web/{name}")
    return FileResponse(path, media_type="text/css; charset=utf-8")


@app.get("/")
def index():
    path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(path):
        return JSONResponse(status_code=500,
                            content={"detail": "缺少 web/index.html"})
    return FileResponse(path, media_type="text/html; charset=utf-8")


def main(host: str = "127.0.0.1", port: int = 8765,
         open_browser: bool = True) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Agent Desk local server")
    parser.add_argument("--host", default=host)
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--no-browser", action="store_true",
                        help="不自动打开浏览器（测试/无头环境用）")
    args = parser.parse_args()

    host, port = args.host, args.port
    open_browser = open_browser and not args.no_browser

    import uvicorn

    os.makedirs(app_settings.data_dir(), exist_ok=True)

    if open_browser:
        def _open() -> None:
            import time
            import webbrowser

            time.sleep(1.2)
            webbrowser.open(f"http://{host}:{port}")

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
