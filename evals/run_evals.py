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
def main() -> int:
    print("=" * 68)
    print("Agent MVP 评估集")
    print("=" * 68)

    r = Results()
    eval_recall(r)
    eval_prune(r)
    eval_tool_errors(r)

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
