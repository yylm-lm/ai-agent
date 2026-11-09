"""评估套件：eval_recall。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from support.results import DIM, RESET, Results
from support.thresholds import RECALL_MIN_ACCURACY, RECALL_MAX_FALSE_POSITIVES
from data.cases import RECALL_CASES, RECALL_KNOWN_LIMITS

def eval_recall(r: Results) -> None:
    from context_manager import ContextManager

    print("\n[1/24] 召回（记忆该不该注入）")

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

