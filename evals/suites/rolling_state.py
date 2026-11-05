"""评估套件：eval_rolling_state。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os
import tempfile

from support.results import Results
from data.cases import ROLLING_STATE_ERROR_CASES

def eval_rolling_state(r: Results) -> None:
    """滚动状态：事件驱动 + 确定性提取。

    四类事件：文件修改 / 命令执行与报错 / 核心决策 / 待办流转。
    **不调用模型** —— 只看工具名与参数。
    """
    print("\n[10/19] 滚动状态")

    import tempfile

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from rolling_state import (
        RollingState, RollingStateStore, looks_like_error,
        update_from_messages,
    )

    # --- 报错判断（不能依赖 status）---
    bad_err = 0
    for content, expect, note in ROLLING_STATE_ERROR_CASES:
        got = looks_like_error(content)
        if got != expect:
            bad_err += 1
            r.fail(f"{note}: 期望 {expect}，实际 {got}")
    r.suite("报错判断（不看 status）", bad_err == 0,
            f"{len(ROLLING_STATE_ERROR_CASES)} 条样本")

    # --- 四类事件提取 ---
    msgs = [
        HumanMessage("改 token 过期时间"),
        AIMessage("", tool_calls=[{"name": "patch_file",
                                "args": {"path": "src/auth.ts",
                                         "old": "1h", "new": "24h"},
                                "id": "c1"}]),
        ToolMessage("patched line 42", tool_call_id="c1"),
        AIMessage("", tool_calls=[{"name": "bash",
                                "args": {"command": "npm run build"},
                                "id": "c2"}]),
        ToolMessage("error TS2304: Cannot find name 'foo'",
                    tool_call_id="c2"),
        AIMessage("", tool_calls=[{"name": "record_decision",
                                "args": {"text": "放弃方案A，无法处理并发"},
                                "id": "c3"}]),
        ToolMessage("已记录", tool_call_id="c3"),
        AIMessage("", tool_calls=[{"name": "todo_write", "args": {"todos": [
            {"content": "改配置", "status": "completed"},
            {"content": "改代码", "status": "in_progress"},
        ]}, "id": "c4"}]),
        ToolMessage("ok", tool_call_id="c4"),
    ]
    st = RollingState(thread_id="t")
    update_from_messages(st, msgs)

    ok_events = (
        len(st.edits) == 1 and st.edits[0]["path"] == "src/auth.ts"
        and len(st.commands) == 1 and st.commands[0]["ok"] is False
        and "TS2304" in st.last_error
        and len(st.decisions) == 1 and "方案A" in st.decisions[0]["text"]
        and len(st.todos) == 2
    )
    if not ok_events:
        r.fail(f"事件提取不全：edits={len(st.edits)} "
               f"commands={len(st.commands)} decisions={len(st.decisions)} "
               f"todos={len(st.todos)}")
    r.suite("四类事件提取", ok_events)

    # --- 决策取参数而非返回值 ---
    # 实测踩过：返回值是「已记录」，决策文本在参数里。
    ok_dec = st.decisions and st.decisions[0]["text"] != "已记录"
    if not ok_dec:
        r.fail("决策取到了工具返回值，而不是参数")
    r.suite("决策取参数内容", bool(ok_dec))

    # --- 增量：重复调用不重复计数 ---
    st2 = RollingState(thread_id="t")
    update_from_messages(st2, msgs)
    update_from_messages(st2, msgs)
    ok_inc = len(st2.edits) == 1 and len(st2.commands) == 1
    if not ok_inc:
        r.fail(f"重复调用导致重复计数：edits={len(st2.edits)} "
               f"commands={len(st2.commands)}")
    r.suite("增量不重复", ok_inc)

    # --- 报错后成功应清除 last_error ---
    st3 = RollingState(thread_id="t")
    update_from_messages(st3, msgs[:5] + [
        AIMessage("", tool_calls=[{"name": "bash",
                                "args": {"command": "npm run build"},
                                "id": "c9"}]),
        ToolMessage("build succeeded", tool_call_id="c9"),
    ])
    ok_clear = st3.last_error == ""
    if not ok_clear:
        r.fail(f"成功后未清除 last_error：{st3.last_error!r}")
    r.suite("成功后清除报错", ok_clear)

    # --- 持久化 ---
    db = os.path.join(tempfile.mkdtemp(), "r.db")
    s1 = RollingStateStore(db)
    s1.save(st)
    s1.close()
    s2 = RollingStateStore(db)
    loaded = s2.load("t")
    ok_persist = len(loaded.edits) == 1 and loaded.cursor == len(msgs)
    s2.close()
    if not ok_persist:
        r.fail("持久化丢失")
    r.suite("滚动状态持久化", ok_persist)

    # --- 注入：进入 system 且有边界 ---
    from context_manager import ContextManager

    class _Empty:
        def get(self, user_id, category=None):
            return []

    db2 = os.path.join(tempfile.mkdtemp(), "r2.db")
    s3 = RollingStateStore(db2)
    s3.save(st)
    cm = ContextManager()
    out = cm.prepare([HumanMessage("继续")], "u", _Empty(),
                     thread_id="t", rolling_state_store=s3)
    sysmsg = out["system"]
    ok_inject = ("## Rolling State" in sysmsg
                 and "<<<ROLLING_STATE" in sysmsg
                 and "放弃方案A" in sysmsg
                 and "改代码" in sysmsg)
    if not ok_inject:
        r.fail("滚动状态未正确注入 system")
    r.suite("滚动状态注入 system", ok_inject)

    # --- 空状态不注入 ---
    # 注意：这里必须用**仍然打开**的 store，否则 prepare 会抛异常
    # 被 except 吞掉，导致「什么都没注入」也算通过 —— 假保护。
    out2 = cm.prepare([HumanMessage("你好")], "u", _Empty(),
                      thread_id="never-used", rolling_state_store=s3)
    ok_empty = "## Rolling State" not in out2["system"]
    if not ok_empty:
        r.fail("空状态仍然注入了 Rolling State")
    r.suite("空状态不注入", ok_empty)
    s3.close()



