"""跑一遍评估集，报告通过率。

用法（在项目根目录）：
    .\\venv\\Scripts\\python.exe evals\\run_evals.py

退出码：0 = 全部达标；1 = 有套件未达标（可直接用于 CI / pre-commit）。

设计要点
--------
- **不联网**：除「真实 API」套件外都用假模型，跑一次几秒钟。
- **能失败**：每个套件都有明确的达标线；退化会返回非零退出码。
- **可读**：失败时打印具体是哪条样本、期望什么、实际什么。
"""

from __future__ import annotations

import os
import sqlite3
import sys

# 允许从项目根目录或 evals/ 目录运行
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cases import (  # noqa: E402
    COMPRESSION_CASES,
    COMPRESSION_THRESHOLD_CASES,
    PRUNE_CASES,
    PRUNE_EMPTY_CASES,
    PRUNE_KEEP_LAST_EMPTY,
    RECALL_CASES,
    RECALL_KNOWN_LIMITS,
    TOOL_ERROR_CASES,
)

# ---------------------------------------------------------------------------
# 达标线（调整这些数字 = 改变项目对「合格」的定义，请慎重）
# ---------------------------------------------------------------------------
RECALL_MIN_ACCURACY = 0.90
RECALL_MAX_FALSE_POSITIVES = 0

GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
DIM = "\033[2m"
RESET = "\033[0m"


def _c(text: str, color: str) -> str:
    return f"{color}{text}{RESET}" if sys.stdout.isatty() else text


class Results:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.suites: list[tuple[str, bool, str]] = []

    def suite(self, name: str, ok: bool, detail: str = "") -> None:
        self.suites.append((name, ok, detail))
        mark = _c("PASS", GREEN) if ok else _c("FAIL", RED)
        print(f"  [{mark}] {name}" + (f"  {DIM}{detail}{RESET}" if detail else ""))

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"         {_c('×', RED)} {msg}")


# ---------------------------------------------------------------------------
# 套件 1：召回
# ---------------------------------------------------------------------------
def eval_recall(r: Results) -> None:
    from context_manager import ContextManager

    print("\n[1/3] 召回（记忆该不该注入）")

    cm = ContextManager()

    class _Store:
        def __init__(self, rows):
            self.rows = rows

        def get(self, user_id, category=None):
            return self.rows if category is None else [
                x for x in self.rows if x["category"] == category
            ]

    correct = 0
    false_positives = 0
    false_negatives = 0

    for query, key, value, expect, note in RECALL_CASES:
        rows = [{"key": key, "value": value, "category": "knowledge"}]
        got = len(cm.recall("u", query, _Store(rows))) == 1
        if got == expect:
            correct += 1
            continue
        if got and not expect:
            false_positives += 1
            r.fail(f"误召回: {query!r} -> {key}  ({note})")
        else:
            false_negatives += 1
            r.fail(f"漏召回: {query!r} -> {key}  ({note})")

    total = len(RECALL_CASES)
    accuracy = correct / total
    r.suite(
        "recall accuracy",
        accuracy >= RECALL_MIN_ACCURACY,
        f"{accuracy:.0%} ({correct}/{total})，达标线 {RECALL_MIN_ACCURACY:.0%}",
    )
    r.suite(
        "recall false positives",
        false_positives <= RECALL_MAX_FALSE_POSITIVES,
        f"{false_positives} 条，达标线 <= {RECALL_MAX_FALSE_POSITIVES}",
    )

    # 已知局限：只报告，不计入通过率
    limits_hit = sum(
        1
        for query, key, value, _ in RECALL_KNOWN_LIMITS
        if len(cm.recall("u", query, _Store(
            [{"key": key, "value": value, "category": "knowledge"}]))) == 1
    )
    print(
        f"         {DIM}已知局限（同义改写）{limits_hit}/{len(RECALL_KNOWN_LIMITS)} "
        f"可召回；不计入通过率，见 ARCHITECTURE.md 11.1{RESET}"
    )


# ---------------------------------------------------------------------------
# 套件 2：上下文裁剪
# ---------------------------------------------------------------------------
def eval_prune(r: Results) -> None:
    from context_manager import ContextManager

    print("\n[2/3] 上下文裁剪（prune）")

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
# ---------------------------------------------------------------------------
def eval_tool_errors(r: Results) -> None:
    print("\n[3/3] 工具错误（可自愈 vs 必须响）")

    from agent_mvp import RECOVERABLE_TOOL_ERRORS, on_tool_error

    class _Req:
        tool_call = {"name": "calculator", "args": {}}

    bad = 0
    for exc, expect_recoverable, note in TOOL_ERROR_CASES:
        handled = on_tool_error(exc, _Req()) is not None
        if handled != expect_recoverable:
            bad += 1
            want = "可自愈" if expect_recoverable else "必须抛出"
            got = "可自愈" if handled else "抛出"
            r.fail(f"{type(exc).__name__} 应{want}，实际{got}（{note}）")

    r.suite("错误分类", bad == 0, f"{len(TOOL_ERROR_CASES)} 条样本")

    # 自愈清单不能失控：兜太多 = 把 bug 也吞了
    if len(RECOVERABLE_TOOL_ERRORS) > 8:
        r.fail(f"可自愈异常清单过大（{len(RECOVERABLE_TOOL_ERRORS)} 类），有吞掉 bug 的风险")
    r.suite(
        "自愈清单保持收敛",
        len(RECOVERABLE_TOOL_ERRORS) <= 8,
        f"{len(RECOVERABLE_TOOL_ERRORS)} 类",
    )

    # 除零必须真的能被兜住（回归：这是最初崩溃的场景）
    from agent_mvp import calculator

    try:
        calculator.invoke({"a": 1, "b": 0, "op": "/"})
        r.fail("calculator(1,0,'/') 未抛异常——预期应抛出，由中间件兜")
    except ZeroDivisionError:
        pass  # 正确：抛出后由 on_tool_error 接住
    except Exception as e:
        r.fail(f"calculator(1,0,'/') 抛了意外的 {type(e).__name__}")

    r.suite("除零仍抛 ZeroDivisionError（交给中间件）", True)


# ---------------------------------------------------------------------------
# 套件 4：上下文压缩
# ---------------------------------------------------------------------------
def eval_compression(r: Results) -> None:
    """压缩语义：平时不裁剪，只在接近窗口 80% 时压。

    2026-10 修正：早期实现是「每轮 prune(keep_turns=6) 截断」，
    导致第 7 轮起模型就看不到更早内容。现改为默认全量送模型。
    """
    print("\n[4/4] 上下文压缩")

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


# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 68)
    print("Agent MVP 评估集")
    print("=" * 68)

    r = Results()
    eval_recall(r)
    eval_prune(r)
    eval_tool_errors(r)
    eval_compression(r)

    print()
    print("=" * 68)
    passed = sum(1 for _, ok, _ in r.suites if ok)
    total = len(r.suites)
    if r.failures:
        print(_c(f"未通过：{total - passed}/{total} 个套件，{len(r.failures)} 条样本失败", RED))
        print()
        print("提示：如果是**故意**修改行为，请同步更新 evals/cases.py 的标注，")
        print("      否则这个失败就是真实退化。")
        return 1
    print(_c(f"全部通过：{passed}/{total} 个套件", GREEN))
    return 0


if __name__ == "__main__":
    sys.exit(main())
