"""冻结阈值守卫：无人值守时的最后一道防线。

为什么需要
----------
评估集变红时，最省力的「修复」是**降低标准**而不是修 bug：

    断言失败 → 把 RETRIEVAL_MIN_TOP1 从 1.0 改成 0.8 → 变绿了

这在有人盯着时会被发现，**无人值守时不会**。它会一路绿到底，
但项目实际退化了。

所以这个文件把当前标定值**硬编码**成字面量，任何改动都直接失败。
注意：这里刻意不 import 被测常量再比较 —— 那样改常量期望也跟着变，
等于没测。

怎么改这个文件（正当时）
------------------------
确实需要调整阈值时：
  1. 必须有实测数据支撑（新的分布、新的标定过程）
  2. 在 ARCHITECTURE.md 里记录改动理由与前后数据
  3. 改这里的字面量，并在 commit message 里写明「调阈值 + 理由」

**不许为了让某个测试通过而改。**
"""

from __future__ import annotations

import os
import sys

# 本文件在 `evals/support/`，比原来深两层。
# 用它来定位项目根再挂 `src/` —— 但那正是要避免的「数层级」写法，
# 所以这里直接跟着 paths 走：把项目根和 src 都挂上，再 bootstrap。
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from paths import bootstrap  # noqa: E402

bootstrap()

# ---------------------------------------------------------------------------
# 冻结值（2026-10-28 标定）
#
# 格式：(名称, 实际值, 期望值, 说明)
# 期望值全部写字面量 —— 这是本文件存在的意义。
# ---------------------------------------------------------------------------
FROZEN = [
    # --- 上下文窗口（7.3）---
    ("CONTEXT_WINDOW_TOKENS", "context_manager", 1048576,
     "模型窗口，deepseek-flash 的硬限制"),
    ("SUMMARIZE_AT_RATIO", "context_manager", 0.8,
     "压缩触发比例（留 20% 给输出）"),
    ("SUMMARIZE_AT_TOKENS", "context_manager", 838860,
     "= 窗口 × 0.8，压缩阈值"),
    ("HOT_WINDOW_TOKENS", "context_manager", 838860,
     "必须与压缩阈值对齐，不能写死 32768"),
    ("MAX_SINGLE_MESSAGE_TOKENS", "context_manager", 52428,
     "单条消息上限 = 窗口 × 5%"),

    # --- 检索阈值（7.3 末、11.2）---
    ("MIN_RERANK_SCORE", "cold_store", -1.5,
     "重排分数门槛（仅 enable_rerank=True 时生效）"),
    ("MIN_VECTOR_CONFIDENCE", "cold_store", 0.96,
     "无重排时的向量距离门槛，实测分布 0.4245~0.9384"),
    ("DEFAULT_MAX_DISTANCE", "cold_store", 1.08,
     "向量准入距离"),
    ("RRF_K", "hybrid_retrieval", 60,
     "RRF 常数，论文默认值"),

    # --- 工具限制（14）---
    ("MAX_READ_CHARS", "tools_fs", 200000,
     "单次读文件上限"),
    ("MAX_WRITE_CHARS", "tools_fs", 500000,
     "单次写文件上限"),
    ("MAX_TOOL_ROUNDS", "agent_mvp", 40,
     "单轮工具调用上限；25→40 因探索型任务会耗尽（见 agent.md 第 38 条）"),

    # --- 评估阈值（最容易被偷偷放宽的）---
    ("RECALL_MIN_ACCURACY", "evals.run_evals", 0.9,
     "记忆召回准确率下限"),
    ("RETRIEVAL_MIN_RECALL", "evals.run_evals", 1.0,
     "正例召回率下限（必须全中）"),
    ("RETRIEVAL_MIN_TOP1", "evals.run_evals", 1.0,
     "排序 top1 命中率下限"),
    ("RETRIEVAL_MAX_AVG_RETURNED", "evals.run_evals", 2.6,
     "平均返回轮次数上限（噪音指标）"),
]

# 允许「变严」的方向。这些常量越小越严。
LOWER_IS_STRICTER = {
    "MIN_VECTOR_CONFIDENCE",
    "DEFAULT_MAX_DISTANCE",
    "MAX_SINGLE_MESSAGE_TOKENS",
    "RETRIEVAL_MAX_AVG_RETURNED",
}
# 其余常量越大越严（召回率、上限等）。


def _load(module_name: str):
    """按模块名导入，返回模块对象。"""
    import importlib

    return importlib.import_module(module_name)


def check(r) -> None:
    """把所有冻结值逐条比对，不符就记为失败。"""
    print("\n[18/19] 冻结阈值（防偷偷放宽）")

    relaxed = []
    changed = []
    for name, module_name, expected, why in FROZEN:
        try:
            mod = _load(module_name)
            actual = getattr(mod, name)
        except Exception as exc:  # noqa: BLE001
            r.fail(f"{module_name}.{name} 取不到：{type(exc).__name__}: {exc}")
            r.suite(f"冻结 {name}", False, "取不到")
            continue

        ok = actual == expected
        if not ok:
            changed.append(f"{name}: {expected!r} -> {actual!r}")

            # 判断是「放宽」还是「收紧」
            if name in LOWER_IS_STRICTER:
                is_relaxed = actual > expected
            else:
                is_relaxed = actual < expected
            if is_relaxed:
                relaxed.append(name)

        r.suite(f"冻结 {name}", ok, f"{actual!r}")

    if relaxed:
        r.fail(
            "以下阈值被**放宽**了（最可能是为了让测试通过而改）：\n"
            + "\n".join(f"    - {n}" for n in relaxed)
            + "\n  真要让测试过，请修 bug，不要降标准。"
        )
    elif changed:
        # 收紧了：仍算失败（说明有人改了标定），但语气不同
        r.fail(
            "以下阈值被改动（即使是收紧，也需要重新标定并记录理由）：\n"
            + "\n".join(f"    - {c}" for c in changed)
        )

    r.suite("阈值未被放宽", not relaxed,
            f"{len(FROZEN)} 个冻结值" if not relaxed else f"{len(relaxed)} 个被放宽")


def main() -> int:
    """单独跑（不依赖 run_evals 的 Results）。"""
    # sys.path 已在模块顶部设好（_ROOT + src），这里不用再改
    bad = 0
    print("=" * 68)
    print("冻结阈值检查")
    print("=" * 68)
    for name, module_name, expected, why in FROZEN:
        try:
            actual = getattr(_load(module_name), name)
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR ] {name}: {type(exc).__name__}")
            bad += 1
            continue
        if actual == expected:
            print(f"  [ ok ] {name:30} {actual!r}")
        else:
            print(f"  [BAD ] {name:30} {expected!r} -> {actual!r}  ({why})")
            bad += 1
    print()
    if bad:
        print(f"{bad} 个阈值不符。改阈值必须有实测依据，见文件头说明。")
        return 1
    print(f"全部 {len(FROZEN)} 个阈值未变。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
