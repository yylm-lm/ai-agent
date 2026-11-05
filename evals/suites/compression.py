"""评估套件：eval_compression。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import agent_mvp

from support.results import Results
from data.cases import COMPRESSION_CASES, COMPRESSION_THRESHOLD_CASES

def eval_compression(r: Results) -> None:
    """压缩语义：平时不裁剪，只在接近窗口 80% 时压。

    2026-10 修正：早期实现是「每轮 prune(keep_turns=6) 截断」，
    导致第 7 轮起模型就看不到更早内容。现改为默认全量送模型。
    """
    print("\n[4/18] 上下文压缩")

    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.messages.utils import count_tokens_approximately

    from context_manager import (
        CONTEXT_WINDOW_TOKENS,
        SUMMARIZE_AT_RATIO,
        SUMMARIZE_AT_TOKENS,
        SUMMARIZE_KEEP_TURNS,
        ContextManager,
    )

    def _hist(turns, long=False):
        out = []
        for i in range(turns):
            out.append(HumanMessage(f"第{i}轮问题"))
            out.append(AIMessage(f"第{i}轮回答" + ("细节" * 200 if long else "")))
        return out

    # --- 默认不裁剪（最重要的行为修正）---
    default_cm = ContextManager()
    many = _hist(50)
    ok_default = (
        default_cm.keep_turns is None
        and len(default_cm.prune(many)) == len(many)
        and default_cm.prune(many) is not many
    )
    if not ok_default:
        r.fail(
            f"默认应不裁剪：keep_turns={default_cm.keep_turns}，"
            f"prune 返回 {len(default_cm.prune(many))}/{len(many)} 条"
        )
    r.suite("默认不裁剪（全量送模型）", ok_default,
            f"50 轮 -> {len(many)} 条全保留")

    # --- 未超阈值时原样返回 ---
    small_view = default_cm.build_view(
        _hist(3), thread_id="small", summarize=lambda m, previous="": "摘要")
    ok_small = (
        small_view["compressed"] is False
        and small_view["summary"] == ""
        and len(small_view["messages"]) == 6
    )
    if not ok_small:
        r.fail(f"小对话不应压缩：compressed={small_view['compressed']}, "
               f"messages={len(small_view['messages'])}")
    r.suite("未超阈值不压缩", ok_small, "3 轮 -> 6 条原样")

    # --- 阈值常量 ---
    ok_const = (
        CONTEXT_WINDOW_TOKENS == 1_048_576
        and SUMMARIZE_AT_RATIO == 0.8
        and SUMMARIZE_AT_TOKENS == int(CONTEXT_WINDOW_TOKENS * SUMMARIZE_AT_RATIO)
        and default_cm.summarize_at_tokens == SUMMARIZE_AT_TOKENS
    )
    if not ok_const:
        r.fail(f"阈值常量不一致：窗口={CONTEXT_WINDOW_TOKENS}, "
               f"比例={SUMMARIZE_AT_RATIO}, 阈值={SUMMARIZE_AT_TOKENS}, "
               f"默认实例={default_cm.summarize_at_tokens}")
    r.suite("阈值 = 窗口 x 80%", ok_const, f"{SUMMARIZE_AT_TOKENS:,} tokens")

    # --- 触发时机 ---
    bad = 0
    for turns, long, threshold, expect_compressed, note in COMPRESSION_CASES:
        cm = ContextManager(summarize_at_tokens=threshold, summarize_keep_turns=2)
        msgs = _hist(turns, long)
        view = cm.build_view(msgs, thread_id=f"t-{turns}-{threshold}",
                             summarize=lambda m, previous="": "摘要")
        if view["compressed"] != expect_compressed:
            bad += 1
            want = "压缩" if expect_compressed else "不压缩"
            got = "压缩" if view["compressed"] else "不压缩"
            r.fail(f"{note}: 期望{want}，实际{got}")
    r.suite("压缩触发时机", bad == 0, f"{len(COMPRESSION_CASES)} 条样本")

    # --- 阈值语义 ---
    # count_tokens_approximately 对中文约 4 字/token，
    # 不能按「字符数 = tokens*2」构造样本（曾因此写出假失败）。
    def _text_with_tokens(n_tokens: int) -> str:
        if n_tokens <= 0:
            return ""
        lo, hi = 1, max(2, n_tokens * 8)
        while lo < hi:
            mid = (lo + hi) // 2
            if count_tokens_approximately([HumanMessage("填" * mid)]) < n_tokens:
                lo = mid + 1
            else:
                hi = mid
        return "填" * lo

    bad = 0
    for tokens, threshold, expect, note in COMPRESSION_THRESHOLD_CASES:
        cm = ContextManager(summarize_at_tokens=threshold)
        text = _text_with_tokens(tokens)
        old = [HumanMessage(text)] if text else []
        got = cm.should_summarize(old)
        if got != expect:
            bad += 1
            actual = count_tokens_approximately(old) if old else 0
            r.fail(f"{note}: 期望 should_summarize={expect}，实际={got}"
                   f"（实际 {actual} tokens）")
    r.suite("压缩阈值语义", bad == 0, f"{len(COMPRESSION_THRESHOLD_CASES)} 条样本")

    # --- 压缩后保留最近 N 轮原文 ---
    # 注意：这里显式传 keep_n=3，断言必须用 3 而不是模块常量（曾写错）。
    keep_n = 3
    cm_keep = ContextManager(summarize_at_tokens=100, summarize_keep_turns=keep_n)
    big = _hist(10, long=True)
    view_keep = cm_keep.build_view(
        big, thread_id="keep", summarize=lambda m, previous="": "摘要")
    ok_keep = len(view_keep["messages"]) == keep_n * 2
    if not ok_keep:
        r.fail(f"压缩后应保留 {keep_n} 轮原文（{keep_n*2} 条），"
               f"实际 {len(view_keep['messages'])} 条")
    r.suite("压缩后保留最近 N 轮原文", ok_keep,
            f"{len(view_keep['messages'])} 条")

    # --- 默认保留轮数（用**字面量**断言）---
    # 不能用 `len(...) == SUMMARIZE_KEEP_TURNS * 2`：常量被改时
    # 期望值也跟着变，两边永远相等，等于没守住（本项目第三次踩到）。
    cm_def = ContextManager(summarize_at_tokens=100)
    view_def = cm_def.build_view(
        _hist(20, long=True), thread_id="def",
        summarize=lambda m, previous="": "摘要")
    ok_def = (
        SUMMARIZE_KEEP_TURNS == 6
        and len(view_def["messages"]) == 12
    )
    if not ok_def:
        r.fail(f"默认应保留 6 轮原文（12 条）：SUMMARIZE_KEEP_TURNS="
               f"{SUMMARIZE_KEEP_TURNS}，实际保留 {len(view_def['messages'])} 条")
    r.suite("默认保留 6 轮原文", ok_def,
            f"{SUMMARIZE_KEEP_TURNS} 轮 / {len(view_def['messages'])} 条")

    # --- 核心约束：压缩绝不改写 Checkpoint ---
    cm_ck = ContextManager(summarize_at_tokens=100, summarize_keep_turns=2)
    msgs = _hist(10, long=True)
    before = list(msgs)
    view_ck = cm_ck.build_view(msgs, thread_id="ck",
                               summarize=lambda m, previous="": "摘要")
    ok_ck = msgs == before and view_ck["messages"] is not msgs
    if not ok_ck:
        r.fail("build_view 改写或复用了传入的消息列表（不应改写 Checkpoint 数据）")
    r.suite("压缩不改写 Checkpoint 数据", ok_ck)

    # --- 摘要失败要降级 ---
    from agent_mvp import make_summarizer

    class _Boom:
        def invoke(self, *a, **k):
            raise RuntimeError("summary model down")

    s = make_summarizer(_Boom())
    ok_deg = (
        s([HumanMessage("hi")], previous="旧摘要") == "旧摘要"
        and s([HumanMessage("hi")], previous="") == ""
    )
    if not ok_deg:
        r.fail("摘要失败时未正确降级")
    r.suite("摘要失败降级为不压缩", ok_deg)

    # --- 未超阈值时绝不调用摘要模型（省钱）---
    cm_cost = ContextManager()   # 默认 83.8 万阈值
    calls = []
    for i in range(20):
        cm_cost.build_view(
            _hist(i + 1), thread_id="cost",
            summarize=lambda m, previous="": (calls.append(1), "摘要")[1])
    ok_cost = len(calls) == 0
    if not ok_cost:
        r.fail(f"未达阈值却调用了摘要模型 {len(calls)} 次")
    r.suite("未达阈值不烧钱", ok_cost, "20 轮 0 次调用")



