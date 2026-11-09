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
import re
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
import policy  # noqa: E402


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
        #    模式与权限在这一层注入 —— 工具构造时就带上策略，
        #    所以 CLI / app / 评估集都走同一套规则（见 agent_mvp._apply_policy）。
        mode, permission = policy.normalize(
            self.settings.get("mode"), self.settings.get("permission"))
        self.mode, self.permission = mode, permission
        coding_tools = agent_mvp.create_coding_tools(
            workspace=self.workspace, mode=mode, permission=permission)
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
                HumanInTheLoopMiddleware(
                    interrupt_on=self._interrupt_on()),
                ToolErrorMiddleware(on_error=agent_mvp.on_tool_error),
            ],
            checkpointer=saver,
            context_schema=agent_mvp.Context,
        )
        self._ctx = agent_mvp.Context(user_id=LOCAL_USER_ID)

    def _interrupt_on(self) -> dict:
        """按当前模式/权限决定哪些工具要中断等确认。

        `HumanInTheLoopMiddleware` 收的是一份静态映射，
        **没法按单次调用的参数判断**。所以 run_command 的处理只能粗一档：
        - 非只读权限下，`run_command` 始终列为「要确认」。
          真正的只读命令（ls/git status）在我们的 `check_command`
          里本是免确认的，这里会多问一次 —— 这是有意的取舍：
          问多一次的代价是点一下，问漏一次的代价是 `rm -rf` 没人看见。
        - 只读权限 / 计划模式下不列任何工具：那些写操作在
          `_apply_policy` 的工具层就被拒了，走不到中断这一步。

        更细的「只读命令不问」判断在 `policy.needs_approval()`
        里，供不经 HumanInTheLoop 的入口（CLI、评估）使用。
        """
        if self.mode == policy.MODE_PLAN \
                or self.permission == policy.PERM_READONLY:
            return {}
        # **必须用 self._agent_mvp**：本方法是独立方法，
        # `build()` 里那个 `import agent_mvp` 是局部名字，出了函数就没了。
        # 直接写 `agent_mvp.CONFIRM_TOOLS` 会 NameError，而它发生在
        # Runtime 构建期 —— 表现是「app 起来了但什么都点不动」。
        confirm = dict(self._agent_mvp.CONFIRM_TOOLS)
        if self.permission != policy.PERM_FULL:
            confirm["run_command"] = True
        else:
            # 完全权限：写文件不再问，但命令仍然问（它能做写文件做不到的事）
            confirm.pop("write_file", None)
            confirm.pop("patch_file", None)
            confirm["run_command"] = True
        return confirm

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
        """每个工具的元信息。

        `needs_approval` 必须反映**当前模式/权限下的真实行为**，
        不能直接读 CONFIRM_TOOLS —— 否则完全权限下前端仍显示
        「需要确认」，而实际上不问了。用户看到的和实际发生的
        对不上，是最容易让人不信任的一类 bug。
        """
        out = []
        for t in self.tools:
            doc = (getattr(t, "description", "") or "").strip()
            out.append({
                "name": t.name,
                "description": (doc.splitlines() or [""])[0][:140],
                # run_command 按命令内容决定，这里给「最坏情况」：
                # 它确实可能问，所以标 True，由前端文案解释。
                "needs_approval": policy.needs_approval(
                    self.mode, self.permission, t.name, {}),
                "blocked": not policy.check(
                    self.mode, self.permission, t.name, {})[0],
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
            put("error", _classify_error(exc, runtime))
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


# 上游返回的 HTTP 状态码（形如 `Error code: 502`）。
# 为什么必须单独识别：langchain/openai 抛的是 `OpenAIAPIError`，
# 消息里只有 "Error code: 502"，**不含 connect / timeout 这些词**。
# 于是落进最后的 `else` 分支，用户看到的是
# `OpenAIAPIError: Error code: 502` —— 无法理解、也没有重试按钮。
# 实测：fake 服务返回 502 时，错误分类三条断言全挂。
_HTTP_STATUS_PATTERN = re.compile(r"(?:error code|status code)[:\s]+(\d{3})")

# 这些状态码代表「服务端/网关临时问题」，等一下重试可能就通了。
_TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
# 这些代表请求本身有问题，重试无意义。
_PERMANENT_STATUS = frozenset({400, 401, 403, 404, 405, 413, 422})


def _http_status_of(exc: Exception) -> int | None:
    """从异常里抽出上游 HTTP 状态码；抽不到返回 None。"""
    text = f"{type(exc).__name__} {exc}"
    match = _HTTP_STATUS_PATTERN.search(text.lower())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _classify_error(exc: Exception, runtime=None) -> dict:
    """把异常翻译成给用户看的一条 error 事件。

    为什么单独成函数
    --------------
    原来是一串 `elif` 写在 `except` 里，有三问题：
      1. **漏掉上游状态码**（`Error code: 502` 不含 connect/timeout
         这些词，落进最后的 else，用户看到 `OpenAIAPIError: Error code: 502`）；
      2. 分支顺序靠字符串匹配，`401` 判断在 `connect` 之前才能不被吞
         —— 这种隐式依赖很容易被后来的改动破坏；
      3. 无法单独测试（必须跑起整轮对话）。

    输出约定：
      message    给用户看的中文，必须可行动
      detail     原始异常（**已脱敏**），供排查
      retriable  true = 前端显示「重试」按钮
    """
    name = type(exc).__name__
    text = f"{name} {exc}".lower()
    status = _http_status_of(exc)

    # --- 工具调用上限（不是"错误"，是预算用尽）---
    if "recursion" in text:
        limit = 25
        if runtime is not None:
            try:
                limit = int(runtime.settings.get("max_tool_rounds") or 25)
            except (TypeError, ValueError):
                limit = 25
        return {"message": (
            f"达到工具调用上限（{limit} 轮），本轮已停止。"
            "历史已保留，建议把任务拆小一点。")}

    # --- 鉴权 ---
    if status in (401, 403) or "unauthorized" in text \
            or "api key" in text or "invalid_api_key" in text:
        return {
            "message": "模型接口鉴权失败。请检查设置里的 API key 与 base_url。",
            "detail": _safe_detail(exc, 500),
            "retriable": False,
        }

    # --- 超时（要在「网络」之前判：超时消息里也可能有 connect 字样）---
    if status == 408 or "timeout" in text or "timed out" in text:
        return {
            "message": "模型接口超时，稍后可以重试。",
            "detail": _safe_detail(exc, 500),
            "retriable": True,
        }

    # --- 上游状态码（langchain 抛 OpenAIAPIError，消息里只有 Error code: N）---
    if status is not None:
        if status in _TRANSIENT_STATUS:
            hint = {
                429: "请求太频繁，等几秒再试。",
                500: "模型服务端出错。",
                502: "模型网关返回 502（上游挂了或中转地址不对）。",
                503: "模型服务暂时不可用。",
                504: "模型网关超时。",
            }.get(status, "模型服务临时不可用。")
            return {
                "message": f"{hint}（HTTP {status}）可稍后重试。",
                "detail": _safe_detail(exc, 500),
                "retriable": True,
            }
        if status in _PERMANENT_STATUS:
            return {
                "message": (
                    f"模型接口拒绝了请求（HTTP {status}）。"
                    "检查 base_url / 模型名称是否与供应商一致。"),
                "detail": _safe_detail(exc, 500),
                "retriable": False,
            }
        return {
            "message": f"模型接口返回 HTTP {status}。可稍后重试。",
            "detail": _safe_detail(exc, 500),
            "retriable": True,
        }

    # --- 连接层 ---
    if "connect" in text or _is_transient_network(exc) \
            or "getaddrinfo" in text or "name or service not known" in text:
        # 网络抖动很常见（尤其在国内直连境外 API），
        # 原始异常只有 "Connection error."，对用户毫无意义。
        # retriable 让前端显示「重试」按钮 —— 免得重新打一遍字。
        return {
            "message": ("连不上模型接口。检查网络 / base_url，"
                        "或换个中转地址后重试。"),
            "detail": _safe_detail(exc, 500),
            "retriable": True,
        }

    # --- 兜底：仍要给可读的名字，不要把裸异常当成唯一信息 ---
    return {
        "message": f"{name}：{_redact(str(exc))[:200]}",
        "detail": _safe_detail(exc, 800),
    }


_KEY_PATTERN = re.compile(r"\b(sk-[A-Za-z0-9_\-]{6,}|"
                          r"Bearer\s+[A-Za-z0-9_\-\.]{10,})")


def _redact(text: str) -> str:
    """把错误详情里的密钥抹掉。

    为什么要这一步
    --------------
    错误分支会把原始异常写进 SSE 的 `detail` 字段回显给前端。
    多数供应商的报错是安全的（"Invalid API key"），但**有些网关会把
    你提交的 key 原样回显在错误消息里**（例如
    `Incorrect API key provided: sk-abcdef...xyz`）。一旦发生，
    密钥就出现在浏览器、截图、以及任何贴出来的 issue 里。

    实测教训（项目历史）：曾有 `.env` 被写成 1 个字节，导致真实 API
    测试静默失效。密钥出现在不该出现的地方，代价远高于漏掉一点细节。

    只做两件事：抹掉 `sk-...` 与 `Bearer ...`；保留其余内容供排查。
    """
    if not text:
        return text
    return _KEY_PATTERN.sub("[已隐去]", text)


def _safe_detail(exc: Exception, limit: int = 500) -> str:
    """给前端的错误详情：截断 + 脱敏。"""
    return _redact(str(exc)[:limit])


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
    # 模式/权限的描述一并发给前端：开关的档位、文案、提示都由 policy
    # 单一来源生成，避免前端再抄一份中文导致两处不一致。
    view["policy"] = policy.describe(
        settings.get("mode"), settings.get("permission"))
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


@app.post("/api/policy")
def set_policy(body: dict):
    """切换模式 / 权限。

    不走 `/api/settings`：那个接口会重建整个运行时（重新装记忆库、
    重开 sqlite、重建冷存储），切个开关不该有这种代价。
    这里只换工具门禁与中断表，然后**保留同一份 checkpoint**——
    用户的会话不会因为切了模式就丢。

    为什么必须重建而不是改标志位：模式和权限是在
    `create_coding_tools()` 构造时注入闭包的（见 agent_mvp
    `_apply_policy`），`HumanInTheLoopMiddleware.interrupt_on`
    也是构造期参数。改标志位不足以让它们生效。
    """
    if TURN_LOCK.locked():
        raise HTTPException(status_code=409, detail="有任务在跑，先停止再切换")

    mode, permission = policy.normalize(body.get("mode"), body.get("permission"))
    try:
        app_settings.save({"mode": mode, "permission": permission})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    global _runtime
    with _runtime_lock:
        _runtime = None
    try:
        runtime = get_runtime()
    except HTTPException as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None

    return {
        "ok": True,
        "policy": policy.describe(mode, permission),
        "tools": runtime.tool_meta(),
    }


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


def _is_git_repo(path: str) -> bool:
    """是不是一个 git 仓库根（选工作区时这个信号很有用）。"""
    return os.path.isdir(os.path.join(path, ".git"))


@app.get("/api/fs/dirs")
def list_dirs(path: str = ""):
    r"""目录选择器：只列目录，不读文件内容。

    `path` 留空 = 列出**驱动器 / 常用位置**（Windows 下 C:\、D:\ 等，
    其它平台给 / 与用户目录）。这是「浏览」按钮打开时该看到的东西 ——
    原来直接列用户目录，用户想选 D 盘还得自己输路径。

    返回里带 `writable`：选了一个只读目录时（Program Files、网络盘），
    前端可以立刻提示，而不是等到保存时才报错。
    """
    # --- 空路径：给根位置列表 ---
    if not path:
        roots: list[dict] = []
        if os.name == "nt":
            import string

            for letter in string.ascii_uppercase:
                drive = f"{letter}:\\"
                if os.path.isdir(drive):
                    roots.append({"name": drive, "path": drive})
        else:
            roots.append({"name": "/", "path": "/"})
        home = os.path.expanduser("~")
        if os.path.isdir(home):
            roots.append({"name": "用户目录", "path": home})
        common = [
            ("桌面", os.path.join(home, "Desktop")),
            ("文档", os.path.join(home, "Documents")),
            ("项目 / Workspace", os.path.join(home, "workspace")),
        ]
        for label, p in common:
            if os.path.isdir(p):
                roots.append({"name": label, "path": p})
        return {"path": "", "parent": "", "dirs": roots, "roots": True,
                "home": home, "writable": False}

    target = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(target):
        raise HTTPException(
            status_code=400,
            detail=f"这个路径不存在或不是目录：{target}")

    entries = []
    try:
        names = sorted(os.listdir(target),
                       key=lambda n: (not n.lower().startswith("a"),
                                      n.lower()))
    except PermissionError:
        raise HTTPException(
            status_code=403,
            detail=f"没有权限读取：{target}。"
                   "（系统保护目录 / 其他账户的目录常见此情况）") from None
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"读取失败 {target}：{type(exc).__name__}") from None

    for name in names:
        # 不再一律跳过点开头的目录：`.config`、`.github` 也可能就是
        # 用户要选的目标。改成只跳过明确的系统噪声。
        if name in (".", "..", "System Volume Information", "$RECYCLE.BIN"):
            continue
        full = os.path.join(target, name)
        if not os.path.isdir(full):
            continue
        entries.append({
            "name": name,
            "path": full,
            # 前端用它显示一个 git 标记，帮助识别「这是个项目」
            "is_git": _is_git_repo(full),
        })

    # 可写性探测：直接尝试创建再删除，比查 ACL 更准（跨平台也可用）。
    writable = False
    try:
        probe = os.path.join(target, ".ad_write_probe")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        writable = True
    except OSError:
        writable = False

    parent = os.path.dirname(target.rstrip(os.sep)) or target
    return {
        "path": target,
        "parent": parent,
        "dirs": entries,
        "roots": False,
        "home": os.path.expanduser("~"),
        "is_git": _is_git_repo(target),
        "writable": writable,
    }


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


def _workspace_db_paths() -> list[str]:
    """所有**已知工作区**的会话库路径。

    为什么要跨工作区读
    ------------------
    每个工作区把数据存在自己的 `.agent_data/agent.db`（见 `Runtime.data_dir`），
    所以「切换工作区后会话消失」在物理上是正常的 —— 数据确实在另一个库里。
    但用户的期望是「我在这个 app 里做过的会话，还能找到」，
    而不是「换个目录历史就没了」。

    数据来源两处：
      1. 当前设置里的工作区（一定有）
      2. `AGENT_DATA_DIR/workspaces/<hash>` 里出现过的（只读工作区的降级位置）
    两者取并集，并按真实路径去重 —— 同一个目录只算一次。
    """
    from app_settings import data_dir as app_data_dir

    paths: list[str] = []
    current = current_settings().get("workspace") or ""
    if current:
        paths.append(os.path.join(current, ".agent_data", "agent.db"))
    fallback_root = os.path.join(app_data_dir(), "workspaces")
    if os.path.isdir(fallback_root):
        for name in os.listdir(fallback_root):
            candidate = os.path.join(fallback_root, name, "agent.db")
            if os.path.exists(candidate):
                paths.append(candidate)
    # 只保留存在的、去重后的
    seen, out = set(), []
    for p in paths:
        real = os.path.realpath(p)
        if real in seen or not os.path.exists(real):
            continue
        seen.add(real)
        out.append(real)
    return out


def _read_sessions_from_db(db_path: str) -> list[dict]:
    """从某个 agent.db **只读**列出会话。

    刻意不构建 Runtime / agent：
    - 构建 Runtime 会装记忆库、开 sqlite、可能触发模型缓存加载，
      为「列个标题」付这个代价太贵，而且会串改全局状态。
    - 别的库可能正被另一个进程写着，只读打开更安全。
    `mode=ro` 让 sqlite 以只读方式打开；库被占用时直接跳过，不让整个列表失败。
    """
    from langgraph.checkpoint.sqlite import SqliteSaver

    from context_manager import message_content

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True,
                               check_same_thread=False, timeout=3.0)
    except sqlite3.Error:
        return []

    try:
        rows = conn.execute(
            "SELECT thread_id, MAX(checkpoint_id) FROM checkpoints "
            "WHERE checkpoint_ns = '' GROUP BY thread_id "
            "ORDER BY MAX(checkpoint_id) DESC LIMIT 100"
        ).fetchall()
    except sqlite3.Error:
        conn.close()
        return []

    saver = SqliteSaver(conn)
    sessions: list[dict] = []
    for thread_id, _last in rows:
        if str(thread_id) == "user_001" or not str(thread_id).startswith(
                f"{LOCAL_USER_ID}:"):
            # 不是本 app 的会话（CLI 留下的 thread_id 格式不同），跳过。
            continue
        sid = _session_of(str(thread_id))
        try:
            cp = saver.get_tuple({"configurable": {"thread_id": thread_id}})
        except Exception:  # noqa: BLE001
            continue
        if not cp or not cp.checkpoint:
            continue
        channel = cp.checkpoint.get("channel_values") or {}
        messages = channel.get("messages") or []
        if not messages:
            continue

        title = ""
        for msg in messages:
            if str(getattr(msg, "type", "")) in ("human", "user"):
                title = str(message_content(msg) or "").strip()
                break
        sessions.append({
            "id": sid,
            "title": (title[:60] or "新会话"),
            "messages": len(messages),
            "pending": False,     # 别的库里的会话不可能正在本轮等待确认
        })
    conn.close()
    return sessions


@app.get("/api/sessions")
def list_sessions():
    """会话列表，**按工作区分组**。

    返回结构：
      groups: [{workspace, db, current, sessions: [...]}]
      sessions: 所有会话的平铺列表（兼容旧前端）

    `current` 标记哪一组是当前工作区 —— 前端默认展开它。
    为什么要分组：切工作区后数据确实在另一个库里，
    平铺会让用户以为「历史被删了」。
    """
    try:
        runtime = get_runtime()
    except HTTPException:
        return {"sessions": [], "groups": [], "runtime_ready": False}
    except Exception as exc:  # noqa: BLE001
        return {"sessions": [], "groups": [], "runtime_ready": False,
                "error": f"{type(exc).__name__}: {exc}"}

    current_ws = os.path.realpath(current_settings().get("workspace") or "")
    current_db = os.path.realpath(runtime.data_path("agent.db"))

    groups: list[dict] = []
    flat: list[dict] = []

    # 当前工作区：用已构建的 runtime（能算出 pending，最准确）
    rows = runtime._saver.conn.execute(
        "SELECT thread_id, MAX(checkpoint_id) FROM checkpoints "
        "WHERE checkpoint_ns = '' GROUP BY thread_id "
        "ORDER BY MAX(checkpoint_id) DESC LIMIT 100"
    ).fetchall()

    current_sessions: list[dict] = []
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
        current_sessions.append({
            "id": sid,
            "title": (title[:60] or "新会话"),
            "messages": len(messages),
            "pending": has_pending,
        })

    groups.append({
        "workspace": current_ws or "(未设置)",
        "db": current_db,
        "is_current": True,
        "sessions": current_sessions,
    })
    flat.extend(current_sessions)

    # 其他工作区：只读扫描
    for db in _workspace_db_paths():
        if os.path.realpath(db) == current_db:
            continue
        other = _read_sessions_from_db(db)
        if not other:
            continue
        ws = os.path.dirname(os.path.dirname(db))   # .../<ws>/.agent_data/agent.db
        groups.append({
            "workspace": ws,
            "db": os.path.realpath(db),
            "is_current": False,
            "sessions": other,
        })
        for s in other:
            flat.append({**s, "workspace": ws})

    return {"sessions": flat, "groups": groups, "runtime_ready": True}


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
