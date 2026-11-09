"""评估套件：eval_rolling_cursor。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from support.results import Results
from data.cases import ROLLING_CURSOR_CASES

def eval_rolling_cursor(r: Results) -> None:
    """工具结果必须在「已返回」时才计入状态（cursor 推进时机）。

    实测踩过的真 bug：`after_model` 在「工具调用已发出、结果还没回来」时
    就触发一次，此时把 cursor 推到末尾；下一轮工具结果已到，
    却从 cursor 之后开始扫，整条工具结果被跳过 —— 决策全部丢失。
    """
    print("\n[12/24] cursor 推进时机")

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from rolling_state import RollingState, update_from_messages

    bad = 0
    for roles, want_dec, want_edit, note in ROLLING_CURSOR_CASES:
        msgs = []
        call_id = 0
        for role in roles:
            if role == "u":
                msgs.append(HumanMessage("放弃方案A，记下来"))
            elif role == "tc":
                call_id += 1
                msgs.append(AIMessage("", tool_calls=[{
                    "name": "record_decision",
                    "args": {"text": "放弃方案A"},
                    "id": f"c{call_id}"}]))
            elif role == "t":
                msgs.append(ToolMessage("已记录决策：放弃方案A",
                                       tool_call_id=f"c{call_id}"))

        st = RollingState(thread_id="t")
        update_from_messages(st, msgs)

        if len(st.decisions) != want_dec:
            bad += 1
            r.fail(f"{note}: decisions {len(st.decisions)} != {want_dec}")
        elif len(st.edits) != want_edit:
            bad += 1
            r.fail(f"{note}: edits {len(st.edits)} != {want_edit}")
    r.suite("cursor 推进时机", bad == 0,
            f"{len(ROLLING_CURSOR_CASES)} 条样本")

    # --- 关键回归：分两次调用不应丢工具结果 ---
    msgs_a = [
        HumanMessage("放弃方案A，记下来"),
        AIMessage("", tool_calls=[{"name": "record_decision",
                                "args": {"text": "放弃方案A"}, "id": "c1"}]),
    ]
    msgs_b = msgs_a + [
        ToolMessage("已记录决策：放弃方案A", tool_call_id="c1"),
        AIMessage("已记录。"),
    ]
    st2 = RollingState(thread_id="t")
    update_from_messages(st2, msgs_a)     # 第一次：结果未回
    update_from_messages(st2, msgs_b)     # 第二次：结果已回
    ok_split = len(st2.decisions) == 1
    if not ok_split:
        r.fail(f"分两次调用丢了工具结果：decisions={len(st2.decisions)}")
    r.suite("分两次调用不丢结果", ok_split)

    # --- 反证：无条件推进 cursor 应当丢结果 ---
    # 确保上面的保护不是空的。
    st3 = RollingState(thread_id="t")
    update_from_messages(st3, msgs_a)
    st3.cursor = len(msgs_a)          # 强制模拟旧行为
    update_from_messages(st3, msgs_b)
    ok_control = len(st3.decisions) == 0
    if not ok_control:
        r.fail("反证失败：无条件推进 cursor 时仍提取到决策，"
               "说明保护措施无效或样本无效")
    r.suite("反证：旧行为会丢结果", ok_control)



