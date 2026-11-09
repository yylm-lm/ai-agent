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
import re
import sqlite3
import sys

# 允许从项目根目录或 evals/ 目录运行
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
# **src/ 必须在 sys.path 里**：可执行模块都在那儿。
# 顺序不重要，但不能漏 —— 漏了就是 `ModuleNotFoundError: context_manager`。
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

# **必须在任何 mkdtemp() 之前导入。**
# 这台机器上 tempfile.gettempdir() 返回项目目录，不接这一步的话
# 评估产生的临时目录会全部堆在仓库根目录（实测累积过 756 MB）。
from support import tmpdirs  # noqa: E402,F401  （导入即生效）


# ---------------------------------------------------------------------------
# 达标线（调整这些数字 = 改变项目对「合格」的定义，请慎重）
# ---------------------------------------------------------------------------


# Results 与颜色常量搬到 support/results.py ——
# 否则 suites/*.py 反过来 import 它会形成循环导入。
from support.results import DIM, GREEN, RED, RESET, Results, colored as _c

# 达标线常量在 support/thresholds.py（guard_frozen 也从那里比对）
from support.thresholds import (  # noqa: F401
    RECALL_MAX_FALSE_POSITIVES, RECALL_MIN_ACCURACY,
    RETRIEVAL_MAX_AVG_RETURNED, RETRIEVAL_MAX_FALSE_ANSWER,
    RETRIEVAL_MIN_RECALL, RETRIEVAL_MIN_TOP1,
)

# ===========================================================================
# 套件实现已拆到 evals/suites/
#
# 原文件 2713 行、17 个套件混在一起。现在这里只留：
#   - Results（结果收集）
#   - 公共设施（仓库卫生检查）
#   - main()（调度）
# 套件本身在 suites/ 下一个文件一个，方便定位和单独修改。
# ===========================================================================
from suites.agent_runtime import eval_agent_runtime
from suites.agent_toolkit import eval_agent_toolkit
from suites.chunking import eval_chunking
from suites.code_retrieval import eval_code_retrieval
from suites.concurrency import eval_concurrency
from suites.coding_tools import eval_coding_tools
from suites.compressed_recall import eval_compressed_recall
from suites.compression import eval_compression
from suites.compression_quality import eval_compression_quality
from suites.hot_window import eval_hot_window
from suites.injection import eval_injection
from suites.portability import eval_portability
from suites.policy import eval_policy
from suites.limits import eval_limits
from suites.error_paths import eval_error_paths
from suites.long_conversation import eval_long_conversation
from suites.settings_compat import eval_settings_compat
from suites.prune import eval_prune
from suites.recall import eval_recall
from suites.retrieval import eval_retrieval
from suites.rolling_cursor import eval_rolling_cursor
from suites.rolling_state import eval_rolling_state
from suites.tool_errors import eval_tool_errors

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
            f"  原因：有代码调用了 mkdtemp() 但没 import evals/tmpdirs,\n"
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


# ---------------------------------------------------------------------------
# 耗时监控（B3）
#
# 为什么要监控：全量评估是本机唯一反馈回路，一旦有人引入慢路径
# （例如每个用例都重新加载模型 / 建索引），跑一次从 40 秒变成 3 分钟，
# 没有人会立刻察觉，但那意味着日常开发节奏被拖垮。
#
# **软告警而不是硬失败**：CI 机器性能不可控（冷缓存要下 91MB 模型），
# 硬失败会误伤无关改动。这里只打印提示，不影响退出码。
# ---------------------------------------------------------------------------

SLOW_SECONDS = 90.0          # 超过就提示（字面量，不要改成变量比较）
_SLOW_OVERRIDE_ENV = "AGENT_EVAL_SLOW_SECONDS"


def _slow_threshold() -> float:
    """取阈值。允许用环境变量临时调小，用于**验证告警本身会触发**。

    这条是 B3 卡的硬性要求：不能只写「≥90 秒会警告」而不验证它真的会警告。
    测试时设 `AGENT_EVAL_SLOW_SECONDS=0.1` 跑一遍，确认警告出现。
    """
    import os

    raw = os.environ.get(_SLOW_OVERRIDE_ENV, "").strip()
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return SLOW_SECONDS


def _report_elapsed(elapsed: float) -> None:
    """打印总耗时；超阈值时加一行软告警（不改变退出码）。"""
    import time

    limit = _slow_threshold()
    print()
    print(f"总耗时：{elapsed:.1f} 秒")
    if elapsed >= limit:
        print(
            _c(f"[慢] 本次评估耗时 {elapsed:.1f} 秒，超过 {limit:.0f} 秒。", RED)
        )
        print("     这不是失败，但值得查一下：是不是每次运行都重新加载了模型，")
        print("     或者某个用例在跑真实网络请求。CI 上会更慢。")


# ---------------------------------------------------------------------------
def main() -> int:
    import time

    started_at = time.perf_counter()

    print("=" * 68)
    print("Agent MVP 评估集")
    print("=" * 68)

    # 每次开跑前清空 .sandbox/。
    #
    # 为什么：临时目录被收拢到 .sandbox/ 之后，如果从不清理，
    # 它自己也会无界增长（一次全量评估会产生 20+ 个目录）。
    # 里面全是可丢弃的临时 db，开跑前清掉是安全的 ——
    # 此时还没有任何套件在用它。
    try:
        n = tmpdirs.clean_sandbox()
        if n:
            print(f"{DIM}（已清理上次遗留的 {n} 个临时目录）{RESET}")
    except Exception as exc:  # noqa: BLE001
        print(f"{DIM}（清理沙箱失败，继续：{exc}）{RESET}")

    # 开跑前的仓库根快照（用于判断本次评估有没有新增垃圾）
    junk_before = _scan_root_junk()

    r = Results()
    eval_recall(r)
    eval_prune(r)
    eval_tool_errors(r)
    eval_compression(r)
    eval_compression_quality(r)
    eval_retrieval(r)
    eval_chunking(r)
    eval_injection(r)
    eval_compressed_recall(r)
    eval_rolling_state(r)
    eval_hot_window(r)
    eval_rolling_cursor(r)
    eval_coding_tools(r)
    eval_agent_runtime(r)
    eval_agent_toolkit(r)
    eval_portability(r)
    eval_code_retrieval(r)
    eval_concurrency(r)
    eval_policy(r)
    eval_limits(r)
    eval_error_paths(r)
    eval_long_conversation(r)
    eval_settings_compat(r)

    # 冻结阈值守卫：**必须放在最后一批逻辑套件之前**，
    # 因为它检查的是「别人有没有为了让测试通过而降低标准」。
    # 无人值守运行时，这是唯一能挡住这种作弊的机制。
    try:
        from support.guard_frozen import check as check_frozen

        check_frozen(r)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        r.fail(f"冻结阈值套件崩溃：{type(exc).__name__}: {exc}")
        r.suite("冻结阈值套件可运行", False)

    # 桌面 app（server.py + web）离线全功能评估。
    # 放最后：它要起真 uvicorn + 假 LLM 服务，是全套里最重的一块。
    try:
        from suites.desktop_app import eval_desktop_app

        eval_desktop_app(r)
    except Exception as exc:  # noqa: BLE001 - 套件自身崩溃也算失败
        import traceback

        traceback.print_exc()
        r.fail(f"桌面 app 套件崩溃：{type(exc).__name__}: {exc}")
        r.suite("桌面 app 套件可运行", False)

    # 收尾：判断本次评估有没有往仓库根扔临时目录
    print()
    print("=" * 68)
    print("仓库根目录卫生")
    print("=" * 68)
    _report_root_junk(r, junk_before)

    print()
    print("=" * 68)
    passed = sum(1 for _, ok, _ in r.suites if ok)
    total = len(r.suites)
    elapsed = time.perf_counter() - started_at
    _report_elapsed(elapsed)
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
