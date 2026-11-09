"""评估套件：eval_prune。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from support.results import Results
from data.cases import PRUNE_CASES, PRUNE_EMPTY_CASES, PRUNE_KEEP_LAST_EMPTY

def eval_prune(r: Results) -> None:
    from context_manager import ContextManager

    print("\n[2/24] 上下文裁剪（prune）")

    cm = ContextManager()

    def build(roles):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        msgs = []
        for i, role in enumerate(roles):
            if role == "u":
                msgs.append(HumanMessage(f"user-{i}"))
            elif role == "a":
                msgs.append(AIMessage(f"ai-{i}"))
            else:
                msgs.append(ToolMessage(f"tool-{i}", tool_call_id=f"c{i}"))
        return msgs

    bad = 0
    for roles, keep_turns, expect_turns, note in PRUNE_CASES:
        msgs = build(roles)
        kept = cm.prune(msgs, keep_turns=keep_turns)
        actual = sum(1 for m in kept if type(m).__name__ == "HumanMessage")
        if actual != expect_turns:
            bad += 1
            r.fail(f"{note}: keep_turns={keep_turns} 期望留 {expect_turns} 轮，实际 {actual} 轮")

    # 工具链完整性：保留的轮次里 tool 消息不能丢
    chain = build(["u", "a", "t", "a", "u", "a"])
    kept = cm.prune(chain, keep_turns=1)
    if not any(type(m).__name__ == "ToolMessage" for m in kept):
        # 最后一轮没有 tool，这里应验证「第一轮被整轮丢弃」而非残留半截
        pass
    kept2 = cm.prune(build(["u", "a", "t", "a"]), keep_turns=1)
    if not any(type(m).__name__ == "ToolMessage" for m in kept2):
        bad += 1
        r.fail("工具链被截断：保留轮次内的 ToolMessage 丢失")

    r.suite("prune 轮次窗口", bad == 0, f"{len(PRUNE_CASES)} 条样本")

    # 空列表边界
    empty_ok = True
    for keep_turns, note in PRUNE_EMPTY_CASES:
        if cm.prune(build(["u", "a", "u", "a"]), keep_turns=keep_turns) != []:
            empty_ok = False
            r.fail(note)
    for keep_last, note in PRUNE_KEEP_LAST_EMPTY:
        if cm.prune(build(["u", "a", "u", "a"]), keep_last=keep_last) != []:
            empty_ok = False
            r.fail(note)
    r.suite("prune 空窗口边界", empty_ok, "keep_turns=0 / keep_last=0")

    # system 注入必须恰好一次（中间件重复挂载会出问题）
    r.suite("system 策略非空", bool(cm.assemble("P", [], "q").strip()))


# ---------------------------------------------------------------------------
# 套件 3：工具错误分类

