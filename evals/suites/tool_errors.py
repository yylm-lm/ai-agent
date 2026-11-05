"""评估套件：eval_tool_errors。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import agent_mvp

from support.results import Results
from data.cases import TOOL_ERROR_CASES

def eval_tool_errors(r: Results) -> None:
    print("\n[3/18] 工具错误（可自愈 vs 必须响）")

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

