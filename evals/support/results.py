"""评估结果收集与输出格式。

为什么单独成文件
----------------
拆分 `run_evals.py` 时遇到循环导入：

    suites/*.py  ->  from run_evals import Results
    run_evals.py ->  from suites.xxx import eval_xxx

`Results` 是被所有套件依赖的公共类型，而它又住在调度入口里，
于是入口和套件互相依赖，Python 直接报
`ImportError: partially initialized module`。

把 `Results` 挪出来，依赖方向就变成单向：
    suites/*.py    ->  support.results
    run_evals.py   ->  support.results, suites/*.py
"""

from __future__ import annotations

import sys

GREEN = "\033[32m"
RED = "\033[31m"
DIM = "\033[2m"
RESET = "\033[0m"


def colored(text: str, color: str) -> str:
    """在终端里加颜色；重定向到文件时不加（避免日志满是转义码）。"""
    return f"{color}{text}{RESET}" if sys.stdout.isatty() else text


class Results:
    """收集所有套件的通过/失败，最后汇总。

    每个套件调 `suite()` 记一条结果，出问题时调 `fail()` 记详情。
    两者是分开的：一个套件可以「失败且附带 3 条具体原因」。
    """

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.suites: list[tuple[str, bool, str]] = []

    def suite(self, name: str, ok: bool, detail: str = "") -> None:
        self.suites.append((name, ok, detail))
        mark = colored("PASS", GREEN) if ok else colored("FAIL", RED)
        tail = f"  {DIM}{detail}{RESET}" if detail else ""
        print(f"  [{mark}] {name}{tail}")

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"         {colored('×', RED)} {msg}")

    # ---------- 汇总 ----------
    @property
    def passed(self) -> int:
        return sum(1 for _, ok, _ in self.suites if ok)

    @property
    def total(self) -> int:
        return len(self.suites)

    @property
    def ok(self) -> bool:
        return not self.failures
