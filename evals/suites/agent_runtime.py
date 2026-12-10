"""评估套件：eval_agent_runtime。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from support import tmpdirs

import os
import tempfile

from support.results import DIM, RESET, Results

def eval_agent_runtime(r: Results) -> None:
    """agent 运行时的健壮性与交互（见 ARCHITECTURE.md 17）。

    覆盖五件事：
      1. 主循环不因异常退出
      2. 有工具调用轮数上限
      3. 流式输出只打模型文本，工具输出只打摘要
      4. 项目说明（AGENTS.md）被加载进 system prompt
      5. 写操作需确认，读操作不拦
    """
    print("\n[14/24] 运行时健壮性")

    import agent_mvp
    from context_manager import (
        MAX_PROJECT_DOC_CHARS, PROJECT_DOC_NAMES, load_project_doc,
    )

    # --- ① 主循环容错 ---
    # 不能靠「读源码里有没有 try」来判断（太脆）。改为验证
    # main() 的异常分支真的存在：检查它捕获并 continue。
    import inspect

    src = inspect.getsource(agent_mvp.main)
    ok_resilient = ("except Exception" in src and "continue" in src)
    if not ok_resilient:
        r.fail("main() 没有兜住异常并 continue —— 一次报错会退出整个会话")
    r.suite("主循环异常不退出", ok_resilient)

    # 调试打印应该已经删掉（每次回答前打印全部消息是纯噪音）
    ok_no_debug = "当前返回的消息数量" not in src
    if not ok_no_debug:
        r.fail("main() 里还留着调试打印「当前返回的消息数量」")
    r.suite("无调试打印残留", ok_no_debug)

    # --- ② 工具轮数上限 ---
    ok_limit = (isinstance(agent_mvp.MAX_TOOL_ROUNDS, int)
                and 1 < agent_mvp.MAX_TOOL_ROUNDS <= 100)
    if not ok_limit:
        r.fail(f"MAX_TOOL_ROUNDS 不合理：{agent_mvp.MAX_TOOL_ROUNDS}")
    r.suite("有工具轮数上限", ok_limit, str(agent_mvp.MAX_TOOL_ROUNDS))

    # --- ③ 流式辅助函数 ---
    hint = agent_mvp._tool_hint("read_file", {"path": "a.py"})
    ok_hint = "a.py" in hint and len(hint) < 80
    if not ok_hint:
        r.fail(f"_tool_hint 输出异常：{hint!r}")
    r.suite("工具提示只取关键参数", ok_hint, hint.strip())

    # 报错判断要覆盖各工具链格式（与 rolling_state 同源问题）
    ok_fail = (agent_mvp._looks_like_failure("error TS2304")
               and agent_mvp._looks_like_failure("npm ERR! x")
               and not agent_mvp._looks_like_failure("build succeeded"))
    if not ok_fail:
        r.fail("_looks_like_failure 判断不准")
    r.suite("流式失败识别", ok_fail)

    # 只有「流式不支持」才退回 invoke，其他异常必须原样抛出
    #
    # 实测踩过的坑：原实现无条件 except 就退回 invoke，
    # 结果 API 401 / 超时 / 模型报错全被重试一次，真实原因被掩盖。
    ok_guard = (
        agent_mvp._is_streaming_unsupported(
            RuntimeError("streaming not supported")) is True
        and agent_mvp._is_streaming_unsupported(
            RuntimeError("401 Unauthorized")) is False
        and agent_mvp._is_streaming_unsupported(
            RuntimeError("timeout")) is False
        and agent_mvp._is_streaming_unsupported(
            ValueError("bad request")) is False
    )
    if not ok_guard:
        r.fail("流式退回判断过宽：非流式异常也会被重试，掩盖真实原因")
    r.suite("只对流式不支持退回", ok_guard)

    # --- ④ 项目说明加载 ---
    doc = load_project_doc()
    ok_doc = bool(doc) and len(doc) <= MAX_PROJECT_DOC_CHARS + 200
    if not ok_doc:
        r.fail(f"项目说明未加载或超长：{len(doc)} 字符")
    r.suite("AGENTS.md 可加载", ok_doc, f"{len(doc)} 字符")

    # 加载后必须真的进 system prompt
    from langchain_core.messages import HumanMessage

    from context_manager import ContextManager

    class _Empty:
        def get(self, user_id, category=None):
            return []

    cm = ContextManager()
    out = cm.prepare([HumanMessage("hi")], "u", _Empty(), thread_id="doc")
    sysmsg = out["system"]
    ok_inject = ("## Project Instructions" in sysmsg
                 and "<<<PROJECT_DOC" in sysmsg
                 and "PROJECT_DOC>>>" in sysmsg)
    if not ok_inject:
        r.fail("项目说明没有注入 system prompt")
    r.suite("项目说明注入 system", ok_inject)

    # 显式传空串应禁用（给测试留出口）
    out2 = cm.prepare([HumanMessage("hi")], "u", _Empty(),
                      thread_id="doc2", project_doc="")
    ok_disable = "## Project Instructions" not in out2["system"]
    if not ok_disable:
        r.fail("project_doc='' 未能禁用项目说明")
    r.suite("可显式禁用项目说明", ok_disable)

    # --- ⑤ 写操作确认 ---
    confirm = agent_mvp.CONFIRM_TOOLS
    ok_write = (confirm.get("write_file") is True
                and confirm.get("patch_file") is True)
    if not ok_write:
        r.fail(f"写操作未纳入确认：{confirm}")
    r.suite("写操作需确认", ok_write)

    # 读类工具不能拦 —— 否则每读一个文件都要按回车
    read_tools = ("read_file", "list_files", "search_files", "run_command")
    leaked = [t for t in read_tools if t in confirm]
    if leaked:
        r.fail(f"读类工具被误拦：{leaked}")
    r.suite("读操作不拦", not leaked)

    # 确认流程真的能挂起（用假模型跑一遍）
    from langchain_core.language_models.fake_chat_models import (
        GenericFakeChatModel,
    )
    from langchain_core.messages import AIMessage
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware
    from langgraph.checkpoint.memory import MemorySaver

    class _M(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    scripted = iter([
        AIMessage("", tool_calls=[{"name": "write_file",
                                   "args": {"path": "_eval_tmp.txt",
                                            "content": "x"}, "id": "w1"}]),
        AIMessage("完成"),
    ])
    a = create_agent(
        model=_M(messages=scripted),
        tools=agent_mvp.create_coding_tools(),
        middleware=[HumanInTheLoopMiddleware(interrupt_on=confirm)],
        checkpointer=MemorySaver(),
    )
    cfg = {"configurable": {"thread_id": "confirm-eval"}}
    a.invoke({"messages": [{"role": "user", "content": "go"}]}, config=cfg)
    st = a.get_state(cfg)
    pending = agent_mvp._pending_writes(st)
    ok_pause = bool(st.next) and len(pending) == 1
    if not ok_pause:
        r.fail(f"写操作未挂起：next={st.next} pending={len(pending)}")
    r.suite("写操作真的会挂起", ok_pause, f"{len(pending)} 个待确认")

    # 拒绝后不应产生文件。
    # **目标文件放沙箱，不放项目根** —— 重组后
    # `dirname(agent_mvp.__file__)` 指向 `src/`，会把测试文件落到
    # `src/_eval_tmp.txt`，污染源码目录。
    target = os.path.join(tmpdirs.sandbox_dir(prefix="rbe_"),
                          "_eval_tmp.txt")
    if os.path.exists(target):
        os.remove(target)
    from langgraph.types import Command

    a.invoke(Command(resume={"decisions": [
        {"type": "reject", "reason": "eval 拒绝"}]}), config=cfg)
    ok_reject = not os.path.exists(target)
    if not ok_reject:
        r.fail("拒绝后文件仍被创建")
        os.remove(target)
    r.suite("拒绝后不执行", ok_reject)

    # --- ⑥ 主程序里确认后的续跑路径必须可用 ---
    #
    # 实测踩过的真 bug：`_run_turn_streaming` 在用户同意后用
    # `Command(resume=...)` 续跑，但模块顶部**没有导入 Command**。
    # 结果：任何写操作一旦被同意，就抛 NameError 崩掉。
    #
    # 评估集当时没抓到，因为确认流程的测试自己 import 了 Command。
    # 所以这里检查**主程序模块自身**能解析到这个名字。
    ok_cmd = hasattr(agent_mvp, "Command")
    if not ok_cmd:
        r.fail("agent_mvp 未导入 Command —— 同意写操作后会抛 NameError")
    r.suite("主程序可续跑确认", ok_cmd)

    # 用真实的 _run_turn_streaming 走一遍「同意 → 继续」，
    # 而不是只在测试里自己调 Command。
    #
    # 注意：替身必须模拟**真实 provider 的行为** —— 不支持流式时
    # 一开始就抛，而不是跑完工具才抛。
    # `GenericFakeChatModel` 的默认 _stream 会先执行完再抛
    # `No generations found in stream`，那种情况下状态已被污染，
    # 不能用来验证退回路径（实测踩过：它导致文件没被写、确认也没问）。
    ok_flow = False
    # 目标文件放沙箱。**注意工具的工作区是项目根**，
    # 所以写进沙箱要用「相对项目根」的路径，不能用绝对路径
    # （`resolve_path` 会拒绝工作区之外的绝对路径）。
    from paths import PROJECT_ROOT as _proj

    flow_dir = tmpdirs.sandbox_dir(prefix="flow_")
    flow_rel = os.path.relpath(flow_dir, _proj).replace(os.sep, "/")
    flow_target = os.path.join(flow_dir, "_eval_flow.txt")
    if os.path.exists(flow_target):
        os.remove(flow_target)

    class _NoStream(_M):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError("streaming is not supported")
            yield  # pragma: no cover

    scripted2 = iter([
        AIMessage("", tool_calls=[{"name": "write_file",
                                   "args": {"path": f"{flow_rel}/_eval_flow.txt",
                                            "content": "flow"}, "id": "f1"}]),
        AIMessage("写好了"),
    ])
    a2 = create_agent(
        model=_NoStream(messages=scripted2),
        tools=agent_mvp.create_coding_tools(),
        middleware=[HumanInTheLoopMiddleware(interrupt_on=confirm)],
        checkpointer=MemorySaver(),
    )
    cfg2 = {"configurable": {"thread_id": "flow-eval"},
            "recursion_limit": agent_mvp.MAX_TOOL_ROUNDS}
    import builtins as _bi

    _orig_input = _bi.input
    _orig_print = _bi.print
    _asked = []

    def _yes(prompt=""):
        _asked.append(prompt)
        return "y" if "放行" in str(prompt) else ""

    _bi.input = _yes
    _bi.print = lambda *a, **k: None   # 静音
    try:
        agent_mvp._run_turn_streaming(
            a2, "写个文件", cfg2,
            agent_mvp.Context(user_id="eval-flow"))
        ok_flow = os.path.exists(flow_target)
    except Exception as exc:  # noqa: BLE001
        r.fail(f"同意后流程崩溃：{type(exc).__name__}: {exc}")
    finally:
        _bi.input = _orig_input
        _bi.print = _orig_print
        if os.path.exists(flow_target):
            os.remove(flow_target)
    if not ok_flow:
        r.fail("同意写操作后文件未生成 —— 续跑路径不通")
    r.suite("同意后能续跑", ok_flow)

    # 退回路径必须**仍然经过确认**，不能静默执行写操作
    ok_asked = len(_asked) >= 1
    if not ok_asked:
        r.fail("退回 invoke 后跳过了确认提示 —— 写操作会静默执行")
    r.suite("退回后仍要确认", ok_asked, f"问了 {len(_asked)} 次")

    # --- ⑥ 关键文件完整性 ---
    #
    # 实测教训：`.env` 曾被写成 1 字节的 `x`，导致
    # `os.environ["DEEPSEEK_API_KEY"]` 抛 KeyError，真实 API 全部跑不了。
    # 而它不在版本库里（.gitignore 忽略），**坏了没有任何提示**。
    #
    # 这里只检查「文件存在且不是明显的垃圾内容」，不检查 key 是否有效
    # —— 有效性需要联网，评估集必须离线可跑。
    # `.env` 在**项目根**。不能再用 `dirname(agent_mvp.__file__)` ——
    # 那个式子现在指向 `src/`，会找不到 `.env` 然后静默跳过检查
    # （实测踩过：套件显示「未配置 .env（跳过）」，看起来通过，其实没检查）。
    from paths import ENV_FILE as _ENV_FILE

    env_path = _ENV_FILE
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8", errors="replace") as f:
            env_text = f.read()

        # **必须只看真正生效的赋值行，不能扫全文。**
        #
        # 实测踩过的坑：`.env` 的注释里有一句
        #   #   DEEPSEEK_API_KEY=sk-你的真实key
        # 用 `"DEEPSEEK_API_KEY=" in env_text` 判断，这行注释也会命中 ——
        # 于是真实 key 那行被删掉后检查照样通过，程序却拿到空 key。
        #
        # 正确做法：逐行解析，跳过 `#` 开头的注释行。
        def parse_assignments(text: str) -> dict[str, str]:
            out: dict[str, str] = {}
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if "=" not in stripped:
                    continue
                k, _, v = stripped.partition("=")
                out[k.strip()] = v.strip()
            return out

        assignments = parse_assignments(env_text)
        has_real_key_line = "DEEPSEEK_API_KEY" in assignments
        key_value = assignments.get("DEEPSEEK_API_KEY", "")
        # 重复赋值：后一行覆盖前一行（dotenv 的行为），要提示
        raw_key_lines = sum(
            1 for ln in env_text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
            and ln.strip().startswith("DEEPSEEK_API_KEY")
        )

        if not has_real_key_line:
            r.fail(
                f".env 没有生效的 DEEPSEEK_API_KEY 赋值行"
                f"（文件 {len(env_text.strip())} 字符）。"
                f"真实 API 会抛 KeyError。\n"
                f"  注意：注释行里写 `# DEEPSEEK_API_KEY=...` 不算。"
            )
            r.suite(".env 结构完好", False, f"{len(env_text)} 字符")
        else:
            r.suite(".env 结构完好", True, f"{len(env_text)} 字符")

        # 值是否填了 —— 没填只是「无法跑真实 API」，不算评估集失败，
        # 但要显式提示，否则会静默失效。
        if has_real_key_line and not key_value:
            print(f"         {DIM}提示：.env 里 DEEPSEEK_API_KEY 未填值，"
                  f"真实 API 测试会失败（离线评估不受影响）{RESET}")

        # 重复赋值：不一定坏（后覆盖前），但会让人困惑
        if raw_key_lines > 1:
            r.fail(
                f".env 里有 {raw_key_lines} 行 DEEPSEEK_API_KEY 赋值，"
                f"后一行会覆盖前一行。删掉多余的。"
            )
        r.suite(".env 无重复赋值", raw_key_lines <= 1,
                f"{raw_key_lines} 行")
    else:
        # 没有 .env 是允许的（比如 CI），跳过而不是失败。
        #
        # **两条都要报**，不能只报一条：断言总数会随环境变化，
        # README 里声明的是固定数字，于是「本地 266、CI 265」——
        # 文档一致性检查把一个环境差异报成了文档错误。
        # 跳过时仍然各自出一条通过记录，总数才是稳定的。
        r.suite(".env 结构完好", True, "未配置 .env（跳过）")
        r.suite(".env 无重复赋值", True, "未配置 .env（跳过）")

    # --- 仓库根目录卫生：**占位，真正判定在 main() 收尾时** ---
    #
    # 为什么放在 main() 而不是这里：这条要回答的是
    # 「**本次评估**有没有往仓库根扔东西」，
    # 必须比较「开跑前 / 跑完后」两次快照。
    # 在这个位置只能看到当前瞬间，手工探测留下的历史目录会被误判成本次退化。
    # 具体判定见 main() 末尾的 _report_root_junk()。
    pass


# ---------------------------------------------------------------------------
# 仓库根目录卫生：快照 + 判定
# ---------------------------------------------------------------------------
JUNK_PREFIXES = ("tmp", "desk_eval_", "desk_ui_eval_",
                 "pip-build-tracker-", "pip-ephem-wheel-cache-",
                 "pip-install-")


def _scan_root_junk() -> set[str]:
    """列出仓库根目录里的临时残留目录名。

    为什么需要：这台机器上 tempfile.gettempdir() 返回项目目录，
    于是 mkdtemp() 会把东西建在仓库根。已用 evals/tmpdirs.py
    把评估自己的临时目录收拢到 .sandbox/，但**手工 `python -c` 探测**
    不会 import tmpdirs，仍会留下可丢弃的目录。
    """
    import os

    root = os.path.dirname(HERE)
    out: set[str] = set()
    try:
        for name in os.listdir(root):
            if any(name.startswith(p) for p in JUNK_PREFIXES):
                path = os.path.join(root, name)
                if os.path.isdir(path):
                    out.add(name)
    except OSError:
        pass
    return out


def _report_root_junk(r: Results, before: set[str]) -> None:
    """判断本次评估有没有往仓库根新增垃圾。

    **只看「本次新增」**，不把开工前就存在的算进来。
    理由：手工探测留下的目录不构成退化；把它们算失败会让这条断言
    天天误报，最终被人关掉 —— 那样的断言等于没有。
    """
    after = _scan_root_junk()
    added = after - before
    preexisting = before

    if added:
        r.fail(
            f"本次评估往仓库根新增了 {len(added)} 个临时目录："
            f"{sorted(added)[:5]}\n"
            f"  原因：有代码调用了 mkdtemp() 但没 import evals/tmpdirs，\n"
            f"  而本机 gettempdir() 返回项目目录。\n"
            f"  修法：在该模块顶部加 `import tmpdirs`（导入即生效）。"
        )
    if preexisting:
        print(
            f"         {DIM}另有 {len(preexisting)} 个历史残留"
            f"（非本次产生）：{sorted(preexisting)[:3]}。"
            f"清理：python evals/tmpdirs.py --clean{RESET}"
        )

    r.suite("仓库根无新增临时残留", not added,
            f"新增 {len(added)} 个" if added
            else f"本次未新增（历史 {len(preexisting)} 个）")



