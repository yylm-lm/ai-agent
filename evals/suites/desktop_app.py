"""桌面 app（server.py + web）的常驻评估套件。

为什么必须是常驻（见 agent.md 第 1 条）
--------------------------------------
这个 app 的行为大多是「模糊」的：SSE 事件顺序对不对、审批前文件
真的没落盘吗、会话列表会不会误标待确认 —— 它们没有唯一正确答案，
只能用**带期望标注的样本**驱动一遍看结果。发布前手工点过一遍不算数：
手工验证无法重复，回归时就没了。

离线设计
--------
LLM 用 ``fake_llm_server``（本地 OpenAI 兼容端点，脚本化回复），
HTTP 层用 ``httpx`` 直连 **真实起在随机端口的 uvicorn** —— 不是
TestClient：TestClient 跑在同一个事件循环里，测不出「同一时刻只允许
一轮」这类并发行为，也测不出 SSE 的真实分块。

全部在 ``tempfile`` 隔离目录里跑（agent.md 第 12 条），结束后清理
（含 ``*.db-wal`` / ``*.db-shm``）。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

# **必须在 mkdtemp() 之前导入**：把临时目录收拢到 .sandbox/。
# 之前每个 DeskEnv 都在仓库根目录建一个 desk_eval_*，累积了 128 个。
from support import tmpdirs  # noqa: E402,F401

from support.fake_llm_server import start_fake_llm  # noqa: E402

import httpx  # noqa: E402


# ---------------------------------------------------------------------------
# 测试环境：真 server 进程（线程内 uvicorn），隔离的数据/工作区目录
# ---------------------------------------------------------------------------

class DeskEnv:
    """一个完整隔离的桌面 app 实例：真 server + 假 LLM + 临时目录。"""

    def __init__(self, workspace: str | None = None,
                 enable_cold_store: bool = False):
        import app_settings

        self.base_dir = tempfile.mkdtemp(prefix="desk_eval_")
        self.data_dir = os.path.join(self.base_dir, "appdata")
        self.ws = workspace or os.path.join(self.base_dir, "ws")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.ws, exist_ok=True)
        self.fake, self.llm_url, self.llm_server = start_fake_llm()

        self._orig_env = {
            "AGENT_DATA_DIR": os.environ.get("AGENT_DATA_DIR"),
            "AGENT_WORKSPACE": os.environ.get("AGENT_WORKSPACE"),
        }
        os.environ["AGENT_DATA_DIR"] = self.data_dir
        # 数据目录必须在 import app_settings / server 之前生效：
        # settings.json 的位置由它决定。
        import importlib

        importlib.reload(app_settings)
        import server

        importlib.reload(server)
        self.server_mod = server
        self.settings = {
            "base_url": self.llm_url,
            "api_key": "sk-fake-key-for-eval",
            "model": "fake-chat",
            "workspace": self.ws,
            "context_window": 65536,
            "enable_cold_store": enable_cold_store,
            "enable_rerank": False,
            "max_tool_rounds": 6,
        }
        self._write_settings()

        import uvicorn

        self.config = uvicorn.Config(server.app, host="127.0.0.1", port=0,
                                     log_level="warning")
        self.uvicorn = uvicorn.Server(self.config)
        # 先自建 socket 拿到端口，再交给线程里的 serve(sockets=...)。
        # 不能 run() 完再读 config.servers：那时 socket 还没建好，
        # 也拿不到 port=0 实际分到的端口号（实测 _wait_up 连不上）。
        # 这是 uvicorn 官方文档「编程式启动」给多进程/测试场景的用法。
        import socket as _socket

        sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        sock.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        self.port = sock.getsockname()[1]
        self.thread = threading.Thread(
            target=self.uvicorn.run, args=([sock],), daemon=True)
        self.thread.start()
        self._wait_up()

    # ---- 生命周期 ----
    def _write_settings(self) -> None:
        import app_settings

        path = os.path.join(self.data_dir, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.settings, f, ensure_ascii=False)
        os.environ["AGENT_WORKSPACE"] = self.ws
        # app_settings 在模块级缓存了 _LAUNCH_CWD，reload 会重抓 —— 但我们
        # 每个用例都新建 DeskEnv，settings.json 是它唯一的真实状态源。
        import importlib

        importlib.reload(app_settings)

    def _wait_up(self, timeout: float = 30.0) -> None:
        # 轮询 `/`（静态页）而不是 `/api/health`：health 会触发 runtime
        # 懒构建，把 `.agent_data/` 建出来 —— 只读工作区测试需要它
        # **在构建之前**保持不存在。
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with httpx.Client(timeout=2.0) as c:
                    r = c.get(self.url + "/")
                    if r.status_code == 200:
                        return
            except Exception:
                time.sleep(0.15)
        raise RuntimeError("eval server did not start")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        try:
            self.uvicorn.should_exit = True
            self.thread.join(timeout=10)
        except Exception:
            pass
        try:
            self.llm_server.shutdown()
        except Exception:
            pass
        # 清理连 WAL 附属文件一起（agent.md 第 8 条）
        shutil.rmtree(self.base_dir, ignore_errors=True)
        for key, value in self._orig_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    # ---- 客户端便捷方法 ----
    def chat(self, session: str, message: str,
             timeout: float = 60.0) -> list[tuple[str, dict]]:
        return self.sse("/api/chat", {"session_id": session,
                                      "message": message}, timeout)

    def sse(self, path: str, payload: dict,
            timeout: float = 60.0) -> list[tuple[str, dict]]:
        """POST 并解析 SSE，返回 [(event, data)]。非 2xx 时抛 AssertionError。"""
        with httpx.Client(timeout=timeout) as c:
            with c.stream("POST", self.url + path, json=payload) as r:
                if r.status_code >= 400:
                    body = r.read().decode("utf-8", "replace")
                    raise AssertionError(
                        f"{path} -> {r.status_code}: {body[:300]}")
                events: list[tuple[str, dict]] = []
                event = "message"
                for line in r.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:].strip()
                    elif line.startswith("data: "):
                        try:
                            events.append((event, json.loads(line[6:])))
                        except ValueError:
                            pass
                return events

    def get(self, path: str) -> dict:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(self.url + path)
            assert r.status_code == 200, f"{path} -> {r.status_code}"
            return r.json()


def _kinds(events: list[tuple[str, dict]]) -> list[str]:
    return [e for e, _ in events]


def _deltas(events: list[tuple[str, dict]]) -> str:
    return "".join(d.get("text", "") for e, d in events if e == "delta")


def _wait_file(path: str, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(0.1)
    return os.path.exists(path)


# ---------------------------------------------------------------------------
# 套件本体
# ---------------------------------------------------------------------------

def eval_desktop_app(r) -> None:
    """桌面 app 全功能（离线）。覆盖：

    设置 / 连接测试 / 对话流式 / 工具调用与审批 / 拒绝 /
    残留中断 409 / discard / 取消 / 会话列表与回放 / 删除 /
    只读工作区降级 / 连接抖动重试 / 前端页面完整性
    """
    print("\n[18/24] 桌面 app（离线）")

    env = DeskEnv()
    try:
        _eval_settings_and_test(env, r)
        _eval_plain_chat(env, r)
        _eval_tool_and_approval(env, r)
        _eval_reject(env, r)
        _eval_stuck_interrupt(env, r)
        _eval_sessions(env, r)
        _eval_cancel(env, r)
        _eval_transient_retry(env, r)
        _eval_frontend_page(env, r)
    finally:
        env.stop()

    _eval_readonly_workspace(r)
    _eval_concurrent_turns(r)
    _eval_disconnect_lock_release(r)
    _eval_policy_switch(r)
    _eval_settings_save_runtime(r)


# --- ① 设置与连接测试 ---

def _eval_settings_and_test(env: DeskEnv, r) -> None:
    data = env.get("/api/settings")
    ok = data.get("runtime_ready") is True and data.get("has_api_key") is True
    if not ok:
        r.fail(f"settings 未就绪：{json.dumps(data, ensure_ascii=False)[:200]}")
    r.suite("设置加载且运行时就绪", ok)
    # key 不能以明文回到前端
    leaked = data.get("api_key")
    ok_key = (not leaked) and bool(data.get("api_key_hint"))
    if not ok_key:
        r.fail(f"api_key 明文泄漏给前端：{leaked!r}")
    r.suite("key 打码返回", ok_key)

    with httpx.Client(timeout=10.0) as c:
        resp = c.post(env.url + "/api/settings/test", json={})
    ok_test = resp.status_code == 200 and resp.json().get("models")
    if not ok_test:
        r.fail(f"连接测试失败：{resp.status_code} {resp.text[:200]}")
    r.suite("连接测试返回模型列表", ok_test,
            f"{resp.json().get('models')}")

    # 非法工作区必须被 400 挡住
    with httpx.Client(timeout=10.0) as c:
        resp = c.put(env.url + "/api/settings",
                     json={"workspace": "D:/definitely/not/here"})
    ok_bad = resp.status_code == 400
    if not ok_bad:
        r.fail(f"非法工作区未被拒绝：{resp.status_code}")
    r.suite("非法工作区被拒绝", ok_bad)


# --- ② 纯对话 ---

def _eval_plain_chat(env: DeskEnv, r) -> None:
    env.fake.push({"text": "第一句。第二句。"})
    events = env.chat("t-chat", "打个招呼")
    kinds = _kinds(events)
    deltas = [d for e, d in events if e == "delta"]

    ok_stream = len(deltas) > 1 and _deltas(events) == "第一句。第二句。"
    if not ok_stream:
        r.fail(f"流式增量异常：{len(deltas)} 段, 文本={_deltas(events)!r}")
    r.suite("对话多段流式增量", ok_stream, f"{len(deltas)} 段")

    ok_done = "done" in kinds and "error" not in kinds
    if not ok_done:
        r.fail(f"对话未正常收尾：{kinds}")
    r.suite("对话正常收尾", ok_done, str(kinds))


# --- ③ 工具调用与审批 ---

def _eval_tool_and_approval(env: DeskEnv, r) -> None:
    env.fake.push({"tool_call": {"name": "write_file",
                                 "args": {"path": "note.txt",
                                          "content": "hello desk"}}})
    env.fake.push({"text": "已写入。"})
    events = env.chat("t-tool", "写 note.txt")

    calls = [d for e, d in events if e == "tool_call"]
    ok_args = bool(calls) and calls[0].get("args", {}).get("path") == "note.txt"
    if not ok_args:
        r.fail(f"tool_call 参数缺失：{calls[:1]}")
    r.suite("工具调用带完整参数", ok_args)

    interrupts = [d for e, d in events if e == "interrupt"]
    target = os.path.join(env.ws, "note.txt")
    ok_pause = bool(interrupts) and not os.path.exists(target)
    if not ok_pause:
        r.fail(f"审批前状态异常：interrupt={len(interrupts)} "
               f"文件已存在={os.path.exists(target)}")
    r.suite("写操作中断且未落盘", ok_pause)

    # 预览里要能看到将要写入的内容
    preview = (interrupts[0].get("pending") or [{}])[0].get("preview", "")
    ok_preview = "hello desk" in preview
    if not ok_preview:
        r.fail(f"审批卡缺内容预览：{preview!r}")
    r.suite("审批卡带内容预览", ok_preview)

    # 同意 → 工具结果 → done → 文件落地
    events2 = env.sse("/api/approval", {"session_id": "t-tool",
                                        "decisions": [{"type": "approve"}]})
    kinds2 = _kinds(events2)
    results = [d for e, d in events2 if e == "tool_result"]
    ok_result = any(x.get("name") == "write_file" for x in results)
    ok_file = _wait_file(target) and "hello desk" in open(
        target, encoding="utf-8").read()
    if not (ok_result and ok_file and "done" in kinds2):
        r.fail(f"同意后链路异常：kinds={kinds2} file={ok_file}")
    r.suite("同意后工具执行且落盘", ok_result and ok_file)


# --- ④ 拒绝 ---

def _eval_reject(env: DeskEnv, r) -> None:
    env.fake.push({"tool_call": {"name": "write_file",
                                 "args": {"path": "nope.txt",
                                          "content": "x"}}})
    env.fake.push({"text": "好的，不写了。"})
    env.chat("t-reject", "写 nope.txt")
    events = env.sse("/api/approval", {
        "session_id": "t-reject",
        "decisions": [{"type": "reject", "reason": "eval 拒绝"}]})
    target = os.path.join(env.ws, "nope.txt")
    ok = not os.path.exists(target) and "done" in _kinds(events)
    if not ok:
        r.fail(f"拒绝后仍落盘或未收尾：存在={os.path.exists(target)} "
               f"kinds={_kinds(events)}")
    r.suite("拒绝后不执行且收尾", ok)


# --- ⑤ 残留中断：409 / discard ---

def _eval_stuck_interrupt(env: DeskEnv, r) -> None:
    env.fake.push({"tool_call": {"name": "write_file",
                                 "args": {"path": "stuck.txt",
                                          "content": "s"}}})
    env.chat("t-stuck", "写 stuck.txt")

    # 挂着确认时发新消息 → 必须 409 + pending（不能污染 state 导致 400）
    with httpx.Client(timeout=30.0) as c:
        resp = c.post(env.url + "/api/chat",
                      json={"session_id": "t-stuck", "message": "新消息"})
    body = resp.json() if resp.status_code >= 400 else {}
    detail = body.get("detail") or {}
    ok_409 = (resp.status_code == 409
              and isinstance(detail, dict)
              and detail.get("code") == "pending_approval")
    if not ok_409:
        r.fail(f"残留中断未正确拒绝：{resp.status_code} {str(detail)[:200]}")
    r.suite("残留中断时拒绝新消息(409)", ok_409)

    # discard → 会话恢复可用
    env.fake.push({"text": "知道了。"})
    evs = env.sse("/api/sessions/t-stuck/discard", {})
    ok_discard = "done" in _kinds(evs) and not os.path.exists(
        os.path.join(env.ws, "stuck.txt"))
    if not ok_discard:
        r.fail(f"discard 未恢复会话：{_kinds(evs)}")
    r.suite("discard 恢复会话", ok_discard)

    env.fake.push({"text": "恢复了。"})
    evs2 = env.chat("t-stuck", "继续")
    ok_resume = "done" in _kinds(evs2) and "error" not in _kinds(evs2)
    if not ok_resume:
        r.fail(f"discard 后不能继续对话：{_kinds(evs2)}")
    r.suite("discard 后可继续对话", ok_resume)


# --- ⑥ 会话列表与回放 ---

def _eval_sessions(env: DeskEnv, r) -> None:
    data = env.get("/api/sessions")
    ids = {s["id"] for s in data["sessions"]}
    expect = {"t-chat", "t-tool", "t-reject", "t-stuck"}
    ok_list = expect <= ids
    if not ok_list:
        r.fail(f"会话列表缺会话：{ids}")
    r.suite("会话列表完整", ok_list, f"{len(ids)} 个")

    # 已完成会话不能误标「待确认」，挂着的必须标。
    #
    # **必须同时存在两种状态的会话**这条断言才有意义：全是已完成时，
    # bool(state.next) 与正确实现结果相同，破坏一个条件测不出来
    # （实测：先破坏再跑全绿 —— 假保护）。
    #
    # 触发误标的真实场景：**多轮工具调用的会话**。读类工具不拦、
    # 跑完后 state.next 停在中转节点（index_completed_turn.after_model），
    # 它不是 interrupt —— bool(state.next) 会把这种「已完成」会话标成
    # 待确认，用户会一直等一个不存在的确认框（发布前真实踩过）。
    env.fake.push({"tool_call": {"name": "list_files",
                                 "args": {"path": "."}}})
    env.fake.push({"text": "目录看完了。"})
    env.chat("t-multitool", "看目录")          # 读工具多一轮 → done
    env.fake.push({"tool_call": {"name": "write_file",
                                 "args": {"path": "flagged.txt",
                                          "content": "f"}}})
    env.chat("t-flagged", "写 flagged.txt")   # 挂着确认 → 必须标 pending
    data = env.get("/api/sessions")
    by_id = {s["id"]: s["pending"] for s in data["sessions"]}
    wrongly = [sid for sid in expect | {"t-multitool"}
               if by_id.get(sid)]
    ok_pending = (not wrongly) and by_id.get("t-flagged") is True
    if wrongly:
        r.fail(f"已完成会话被误标待确认：{wrongly}")
    if not by_id.get("t-flagged"):
        r.fail("挂着确认的会话没有被标记待确认")
    r.suite("待确认标记准确", ok_pending)

    hist = env.get("/api/sessions/t-tool")
    kinds = [i["kind"] for i in hist["items"]]
    ok_hist = {"user", "assistant", "tool"} <= set(kinds)
    if not ok_hist:
        r.fail(f"历史缺类型：{kinds}")
    r.suite("历史含 user/assistant/tool", ok_hist)

    tool_item = next((i for i in hist["items"]
                      if i["kind"] == "tool" and i.get("result")), None)
    ok_tool = bool(tool_item) and "note.txt" in json.dumps(
        tool_item, ensure_ascii=False)
    if not ok_tool:
        r.fail("历史工具卡缺结果")
    r.suite("历史工具卡带结果", ok_tool)

    # 删除
    with httpx.Client(timeout=15.0) as c:
        resp = c.delete(env.url + "/api/sessions/t-reject")
    ok_del = resp.status_code == 200 and "t-reject" not in {
        s["id"] for s in env.get("/api/sessions")["sessions"]}
    if not ok_del:
        r.fail(f"删除会话失败：{resp.status_code}")
    r.suite("会话可删除", ok_del)


# --- ⑦ 取消 ---

def _eval_cancel(env: DeskEnv, r) -> None:
    # 用慢回复制造「运行中」状态：本地假 LLM 回包比 cancel 还快的话，
    # 这条就变成永远通过的假保护。加 char_delay 保证窗口足够长。
    env.fake.char_delay = 0.02
    env.fake.push({"text": "这段话会被取消。" * 40})
    result: dict = {}

    def _bg():
        try:
            result["events"] = env.chat("t-cancel", "慢点说", timeout=90)
        except Exception as exc:  # noqa: BLE001
            result["error"] = str(exc)

    t = threading.Thread(target=_bg)
    t.start()
    # 等它真的开始跑（拿到锁）再取消
    time.sleep(1.0)
    with httpx.Client(timeout=10.0) as c:
        c.post(env.url + "/api/cancel")
    t.join(timeout=60)
    env.fake.char_delay = 0.0

    kinds = _kinds(result.get("events") or [])
    ok_cancel = "cancelled" in kinds
    if not ok_cancel:
        r.fail(f"取消未生效：{kinds[:6]}…{kinds[-3:]} "
               f"err={result.get('error')}")
    r.suite("运行中可取消", ok_cancel)

    # 取消后锁必须释放：下一轮能立刻跑
    env.fake.push({"text": "ok"})
    evs = env.chat("t-cancel", "再来")
    ok_unlock = "done" in _kinds(evs)
    if not ok_unlock:
        r.fail(f"取消后锁未释放：{_kinds(evs)}")
    r.suite("取消后锁释放", ok_unlock)


# --- ⑧ 连接抖动重试（无输出时自动再试一次） ---

def _eval_transient_retry(env: DeskEnv, r) -> None:
    import server as sv

    # 单测判定函数：连接类 → 可重试；鉴权类 → 不重试。
    # 不构造 openai 异常实体（AuthenticationError 需要 response 对象，
    # 造假繁琐且脆）；判定函数只看异常名与文本，普通异常等价。
    class _ConnErr(Exception):
        pass

    class _AuthErr(Exception):
        pass

    conn = _ConnErr("APIConnectionError: Connection error.")
    auth = _AuthErr("401 Unauthorized: Invalid API key")
    ok_conn = sv._is_transient_network(conn) is True
    ok_auth = sv._is_transient_network(auth) is False
    if not (ok_conn and ok_auth):
        r.fail(f"瞬断判定错误：connect={ok_conn} auth={ok_auth}")
    r.suite("瞬断/鉴权错误分类正确", ok_conn and ok_auth)

    # 端到端：第一次连接被拒 → 自动重试一次 → 成功
    env.fake.drop_connects = 1
    env.fake.push({"text": "重试成功。"})
    events = env.chat("t-retry", "再说一次")
    kinds = _kinds(events)
    ok_retry = "done" in kinds and "重试成功" in _deltas(events)
    if not ok_retry:
        r.fail(f"瞬断重试未生效：{kinds}")
    r.suite("连接抖动自动重试", ok_retry)


# --- ⑨ 前端页面完整性 ---

def _eval_frontend_page(env: DeskEnv, r) -> None:
    with httpx.Client(timeout=10.0) as c:
        html = c.get(env.url + "/").text

    # 关键交互点必须都在：设置面板、审批卡、流式函数、取消、空状态
    required = ('id="settings"', "approvalCard", "streamTurn",
                "/api/cancel", 'id="empty"', "discard")
    missing = [x for x in required if x not in html]
    ok = not missing
    if not ok:
        r.fail(f"前端缺关键部件：{missing}")
    r.suite("前端关键部件齐全", ok, f"{len(required)} 项")

    # --- 首次启动向导（D2）---
    # 只检查静态 HTML 里有没有这套引导，**不检查它何时弹出**
    # （那需要真实浏览器执行 JS，见下面「向导逻辑」的独立断言）。
    # 为什么仍要查：如果页面里根本没有这些元素，
    # `maybeShowWelcome()` 会静默什么都不做 —— 测了等于没测。
    welcome_parts = ('id="welcome"', "wcGo", "wcSkip", "maybeShowWelcome")
    w_missing = [x for x in welcome_parts if x not in html]
    ok_we = not w_missing
    if not ok_we:
        r.fail(f"首次启动向导缺部件：{w_missing}")
    r.suite("首次启动向导部件齐全", ok_we, f"{len(welcome_parts)} 项")

    # 引导文案必须**具体**：给出可复制的 base_url / model / key 指引。
    # 「请配置 API」这种空话等于没有引导。
    # 注意大小写：页面里写的是 `%LOCALAPPDATA%`（环境变量风格），
    # 断言必须与之完全一致，否则会误报「缺具体信息」。
    guidance_markers = ("api.deepseek.com", "deepseek-flash",
                        "%LOCALAPPDATA%", "11434")
    g_missing = [x for x in guidance_markers if x not in html]
    ok_guide = not g_missing
    if not ok_guide:
        r.fail(f"引导文案缺具体信息：{g_missing}")
    r.suite("引导文案给出可复制的配置", ok_guide,
            f"{len(guidance_markers)} 项")

    # 触发条件必须依据「真的没有 key」，不能用别的近似条件
    ok_trigger = ("has_api_key" in html) and ("maybeShowWelcome(" in html)
    if not ok_trigger:
        r.fail("向导触发条件未接 has_api_key")
    r.suite("向导按 has_api_key 触发", ok_trigger)


# --- ⑩ 只读工作区降级 ---

def _eval_readonly_workspace(r) -> None:
    # 在 runtime 第一次构建**之前**就把 `.agent_data` 做成文件 ——
    # 这样不存在「先建好库再删」的麻烦（Windows 上打开着的 sqlite
    # 文件删不掉，实测 PermissionError）。一个从未启动过的 env
    # 同样能测：get_runtime 是懒构建的，首次 /api/health 才触发。
    env = DeskEnv()
    try:
        blocked = os.path.join(env.ws, ".agent_data")
        with open(blocked, "w", encoding="utf-8") as f:
            f.write("blocked")

        with httpx.Client(timeout=30.0) as c:
            resp = c.get(env.url + "/api/health")
        data = resp.json()
        note = data.get("data_dir_note") or ""
        fallback = data.get("data_dir") or ""
        ok = (resp.status_code == 200
              and note and os.path.isdir(fallback))
        if not ok:
            r.fail(f"只读工作区未降级：{resp.status_code} "
                   f"{json.dumps(data, ensure_ascii=False)[:200]}")
        r.suite("只读工作区自动降级", ok)

        # 降级后 app 必须还能用（否则只是把 500 换成了 200）
        env.fake.push({"text": "降级后仍可用。"})
        events = env.chat("t-readonly", "打个招呼")
        ok_chat = "done" in _kinds(events) and "降级后仍可用" in _deltas(events)
        if not ok_chat:
            r.fail(f"降级后对话不可用：{_kinds(events)}")
        r.suite("降级后功能仍可用", ok_chat)
    finally:
        env.stop()


# --- ⑪ 同一时刻只允许一轮 ---

def _eval_concurrent_turns(r) -> None:
    env = DeskEnv()
    try:
        # 慢回复保证第一轮还没跑完（本地无延迟时 0.3s 内就结束了，
        # 锁已释放，409 永远测不到 —— 那是假保护）。
        env.fake.char_delay = 0.02
        env.fake.push({"text": "慢慢想。" * 50})
        result: dict = {}

        def _bg():
            try:
                result["events"] = env.chat("t-lock", "长回复", timeout=90)
            except Exception as exc:  # noqa: BLE001
                result["error"] = str(exc)

        t = threading.Thread(target=_bg)
        t.start()
        time.sleep(1.0)

        status = []
        with httpx.Client(timeout=10.0) as c:
            resp = c.post(env.url + "/api/chat",
                          json={"session_id": "t-lock2", "message": "并发"})
            status.append(resp.status_code)
        t.join(timeout=60)
        env.fake.char_delay = 0.0

        ok = status == [409]
        if not ok:
            r.fail(f"并发未被拒绝：{status}")
        r.suite("并发第二轮被拒(409)", ok)
    finally:
        env.stop()


def _eval_disconnect_lock_release(r) -> None:
    """客户端中途断开后，锁必须释放（否则刷新页面一次就永久 409）。

    实测踩过的真 bug：SSE 的 generator finally 依赖 uvicorn 关闭流，
    但客户端断开后 uvicorn 未必 close 一个没人读的流 ——
    TURN_LOCK 永久泄漏，之后所有请求 409，只能重启进程。
    修复：worker 线程结束时也释放锁（幂等），另有 10 分钟宽限期兜底。
    """
    env = DeskEnv()
    try:
        env.fake.push({"text": "断开测试。" * 10})
        # 发起后立刻断开（复刻刷新页面 / 关浏览器）
        try:
            with httpx.Client(timeout=0.8) as c:
                with c.stream("POST", env.url + "/api/chat",
                              json={"session_id": "t-drop", "message": "q"}
                              ) as resp:
                    resp.iter_bytes()
        except Exception:
            pass  # 读超时即断开，正是要的效果

        # 等 worker 跑完（本地假 LLM 秒回）
        time.sleep(2.0)

        env.fake.push({"text": "恢复。"})
        with httpx.Client(timeout=30.0) as c:
            resp = c.post(env.url + "/api/chat",
                          json={"session_id": "t-drop2", "message": "again"})
        ok = resp.status_code == 200
        if not ok:
            r.fail(f"断开后锁未释放：{resp.status_code} {resp.text[:120]}")
        r.suite("断开后锁释放", ok)
    finally:
        env.stop()


# --- ⑫ 模式 / 权限切换 ---

def _eval_policy_switch(r) -> None:
    """切换模式与权限，且**必须在限定时间内返回**。

    守护的真 bug（本次实测抓到）：
    `app_settings.save()` 原来用 `tempfile.mkstemp()`，而在这台机器上
    `tempfile.gettempdir()` 返回项目根目录，在该目录创建临时文件会
    **永久挂起**（不是抛异常）。表现是点一下模式开关，整个 app
    再也点不动，服务端日志一片安静。
    所以这里除了断言"切对了"，还必须断言"**秒回**" ——
    只断言最终状态的话，挂起 30 秒后超时也能算失败，但那是测试超时
    而不是明确的时间断言，定位起来会绕远路。
    """
    env = DeskEnv()
    try:
        env.fake.push({"text": "ok"})
        with httpx.Client(timeout=20.0) as c:
            # 切到计划模式
            t0 = time.time()
            resp = c.post(env.url + "/api/policy",
                          json={"mode": "plan", "permission": "workspace"})
            dur = time.time() - t0
            data = resp.json()
            pol = data.get("policy") or {}

            ok_fast = resp.status_code == 200 and dur < 5.0
            if not ok_fast:
                r.fail(f"切模式未在 5 秒内返回：{resp.status_code} "
                       f"{dur:.1f}s（疑似 save 挂起）")
            r.suite("模式切换 5 秒内返回", ok_fast, f"{dur:.2f}s")

            ok_mode = pol.get("mode") == "plan"
            if not ok_mode:
                r.fail(f"模式未切到 plan：{pol}")
            r.suite("切到计划模式", ok_mode, pol.get("mode_label") or "")

            # 计划模式下写工具必须标记 blocked
            tools = {t["name"]: t for t in data.get("tools") or []}
            wf = tools.get("write_file") or {}
            ok_blk = wf.get("blocked") is True
            if not ok_blk:
                r.fail(f"计划模式下 write_file 未标记 blocked：{wf}")
            r.suite("计划模式标记写工具为 blocked", ok_blk)

            # 切到完全权限
            resp2 = c.post(env.url + "/api/policy",
                           json={"mode": "execute", "permission": "full"})
            tools2 = {t["name"]: t for t in resp2.json().get("tools") or []}
            wf2 = tools2.get("write_file") or {}
            ok_full = wf2.get("blocked") is False
            if not ok_full:
                r.fail(f"完全权限下 write_file 仍 blocked：{wf2}")
            r.suite("完全权限放行写文件", ok_full)

            # 非法输入回退默认，不得 500
            resp3 = c.post(env.url + "/api/policy",
                           json={"mode": "nonsense", "permission": "god"})
            pol3 = resp3.json().get("policy") or {}
            ok_fallback = (resp3.status_code == 200
                           and pol3.get("mode") == "execute"
                           and pol3.get("permission") == "workspace")
            if not ok_fallback:
                r.fail(f"非法模式未回退默认：{resp3.status_code} {pol3}")
            r.suite("非法模式/权限回退默认", ok_fallback)

            # 切档后会话不丢
            before = c.get(env.url + "/api/sessions").json()
            c.post(env.url + "/api/policy",
                   json={"mode": "plan", "permission": "readonly"})
            after = c.get(env.url + "/api/sessions").json()
            ok_keep = len(after.get("sessions") or []) >= \
                len(before.get("sessions") or [])
            if not ok_keep:
                r.fail("切档后会话列表减少了")
            r.suite("切档不影响会话", ok_keep)

            # 还原，避免影响后续套件
            c.post(env.url + "/api/policy",
                   json={"mode": "execute", "permission": "workspace"})
    finally:
        env.stop()


# --- ⑬ 配置保存不依赖 tempfile ---

def _eval_settings_save_runtime(r) -> None:
    """`app_settings.save()` 必须在限定时间内完成，且能原子写入。

    为什么单独测：它被 `/api/settings`、`/api/policy` 两条路径调用，
    任一处挂起都会让整个 app 卡死。批量保存还必须不撞临时文件名。

    **必须用隔离数据目录**：默认会写 `%LOCALAPPDATA%/AgentDesk`
    （真实用户配置），评估不该碰它；而且在受限环境里该目录可能
    不可写，那会把「save 挂起」和「目录不可写」混成一个失败。
    """
    import threading

    import app_settings

    # 隔离数据目录（放 .sandbox 下，随评估清理）
    tmp_root = tempfile.mkdtemp(prefix="appsettings_")
    orig_env = os.environ.get("AGENT_DATA_DIR")
    os.environ["AGENT_DATA_DIR"] = tmp_root

    result: dict = {}

    def work() -> None:
        try:
            t0 = time.time()
            first = app_settings.save(
                {"mode": "plan", "permission": "readonly"})
            dur = time.time() - t0
            second = app_settings.save(
                {"mode": "execute", "permission": "workspace"})
            result.update(ok=True, dur=dur,
                          first=(first.get("mode"), first.get("permission")),
                          second=(second.get("mode"),
                                  second.get("permission")))
        except Exception as exc:  # noqa: BLE001
            result.update(ok=False, err=f"{type(exc).__name__}: {exc}")

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout=10.0)

    try:
        if th.is_alive():
            # 关键信号：线程还活着 = save 挂住了，不是慢
            r.fail("app_settings.save() 10 秒未返回（tempfile 挂起？）")
            r.suite("配置保存不挂起", False, "10s 超时")
            return

        ok = bool(result.get("ok")) and result.get("dur", 99) < 5.0
        if not ok:
            r.fail(f"配置保存失败：{result}")
        r.suite("配置保存不挂起", ok, f"{result.get('dur', -1):.2f}s")

        ok_round = result.get("first") == ("plan", "readonly") and \
            result.get("second") == ("execute", "workspace")
        if not ok_round:
            r.fail(f"保存后读回不一致：{result.get('first')} "
                   f"{result.get('second')}")
        r.suite("配置保存后读回一致", ok_round)

        # 临时文件不得残留（用过的手写 tmp 名必须都被 replace 掉）
        leftovers = [n for n in os.listdir(tmp_root) if n.endswith(".tmp")]
        ok_clean = not leftovers
        if not ok_clean:
            r.fail(f"保存后残留临时文件：{leftovers[:5]}")
        r.suite("保存后无 .tmp 残留", ok_clean, f"{len(leftovers)} 个")
    finally:
        if orig_env is None:
            os.environ.pop("AGENT_DATA_DIR", None)
        else:
            os.environ["AGENT_DATA_DIR"] = orig_env
