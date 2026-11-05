"""A1：code_chunking 的单元测试。

覆盖任务卡要求的 6 项验收，全部用**字面量**期望值。
"""

from __future__ import annotations

import os
import sys

# 项目根用来定位 .sandbox，src/ 用来 import 被测模块。
# 本文件在 `evals/checks/`，比重组前深两层 —— 能 import 到东西
# 靠的是下面这两行，不是靠「碰巧在对的层级」。
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from paths import bootstrap  # noqa: E402

bootstrap()

from code_chunking import (  # noqa: E402
    MAX_CHUNK_TOKENS, detect_language, estimate_tokens, split_code,
    split_file,
)

fails = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("PASS  " if ok else "FAIL  ") + name
          + (f"  [{detail}]" if detail else ""))
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------
# ① 基础：3 个函数 + 1 个类 → 4 个 unit（外加 module）
# ---------------------------------------------------------------------------
print("=" * 70)
print("① 基础切分")
print("=" * 70)

SAMPLE = '''"""模块说明。"""

import os

CONST = 1


def alpha(a, b):
    """加法。"""
    return a + b


def beta(x):
    return x * 2


class Gamma:
    """一个类。"""

    def delta(self):
        return 1
'''

units = split_code(SAMPLE)
names = [u.name for u in units]
print(f"  切出 {len(units)} 个单元: {names}")

check("含 module 单元", "<module>" in names)
check("含 alpha", "alpha" in names)
check("含 beta", "beta" in names)
check("含 Gamma", "Gamma" in names)
check("含方法 Gamma.delta", "Gamma.delta" in names)

# 顶层 3 函数/类 + 1 方法 + 1 module = 5
check("共 5 个单元", len(units) == 5, str(len(units)))

# ---------------------------------------------------------------------------
# ② 行号必须精确（字面量，用 splitlines 独立验证）
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("② 行号精确")
print("=" * 70)

lines = SAMPLE.splitlines()
by_name = {u.name: u for u in units}

alpha = by_name["alpha"]
print(f"  alpha: {alpha.start_line}-{alpha.end_line}")
# 独立验证：按行号取出来的内容必须含函数定义
check("alpha 起始行是 def",
      lines[alpha.start_line - 1].strip().startswith("def alpha"),
      lines[alpha.start_line - 1].strip()[:30])
check("alpha 起始行 == 8", alpha.start_line == 8, str(alpha.start_line))
check("alpha 结束行 == 10", alpha.end_line == 10, str(alpha.end_line))
check("alpha 末行是 return",
      "return a + b" in lines[alpha.end_line - 1],
      lines[alpha.end_line - 1].strip())

beta = by_name["beta"]
check("beta 起始行 == 13", beta.start_line == 13, str(beta.start_line))
check("beta 结束行 == 14", beta.end_line == 14, str(beta.end_line))

gamma = by_name["Gamma"]
check("Gamma 起始行 == 17", gamma.start_line == 17, str(gamma.start_line))
check("Gamma 结束行 == 21", gamma.end_line == 21, str(gamma.end_line))

# ---------------------------------------------------------------------------
# ③ 超长函数被切成多个 chunk，且都带 owner
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("③ 超长函数切分")
print("=" * 70)

# 造一个明确超长的函数：50 条语句，每条约 40 token
body = "\n".join(
    f"    value_{i} = compute_something({i}, 'padding_string_here')"
    for i in range(50)
)
LONG = f"def huge():\n{body}\n"

long_units = split_code(LONG)
check("切出 1 个 unit", len(long_units) == 1, str(len(long_units)))
if long_units:
    u = long_units[0]
    print(f"  huge: {u.start_line}-{u.end_line}, {len(u.chunks)} 个 chunk")
    check("chunk 数 >= 2", len(u.chunks) >= 2, str(len(u.chunks)))
    check("每个 chunk 都有 owner",
          all(c.owner == "huge" for c in u.chunks),
          str([c.owner for c in u.chunks]))
    # chunk 的行号必须落在函数范围内
    check("chunk 行号在函数内",
          all(u.start_line <= c.start_line <= c.end_line <= u.end_line
              for c in u.chunks))
    # 第一个 chunk 应从**函数体第一行**开始（def 行之后），
    # 不是从 def 行 —— 因为切的是 body 的语句。
    check("首 chunk 从函数体开始",
          u.chunks[0].start_line == u.start_line + 1,
          f"{u.chunks[0].start_line} vs def 行 {u.start_line}")
    check("chunk 到函数末行结束",
          u.chunks[-1].end_line == u.end_line,
          str(u.chunks[-1].end_line))

# ---------------------------------------------------------------------------
# ④ 语法错误 → [] 且不抛异常
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("④ 语法错误不崩")
print("=" * 70)

try:
    bad = split_code("def broken(:\n    pass\n")
    check("语法错误返回 []", bad == [], str(bad))
    check("语法错误不抛异常", True)
except Exception as exc:  # noqa: BLE001
    check("语法错误不抛异常", False, f"{type(exc).__name__}: {exc}")
    check("语法错误返回 []", False)

# ---------------------------------------------------------------------------
# ⑤ 空文件 / 单行文件
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("⑤ 边界")
print("=" * 70)

check("空串返回 []", split_code("") == [])
check("纯空白返回 []", split_code("   \n\n  ") == [])

single = split_code("x = 1\n")
check("单行返回 1 个 unit", len(single) == 1, str(len(single)))
if single:
    check("单行是 module 级", single[0].kind == "module", single[0].kind)
    check("单行行号 1-1",
          single[0].start_line == 1 and single[0].end_line == 1,
          f"{single[0].start_line}-{single[0].end_line}")

# ---------------------------------------------------------------------------
# ⑥ 语言检测
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("⑥ 语言检测")
print("=" * 70)

check("py → python", detect_language("a/b.py") == "python")
check("pyi → python", detect_language("x.pyi") == "python")
check("js → 空", detect_language("a.js") == "")
check("无扩展名 → 空", detect_language("Makefile") == "")
check("非 python 语言返回 []",
      split_code("const a = 1;", language="javascript") == [])

# ---------------------------------------------------------------------------
# ⑦ 真实文件
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("⑦ 真实文件")
print("=" * 70)

# 被测模块在 src/ 下（本文件在 evals/checks/）
real = split_file(os.path.join(_ROOT, "src", "chunking.py"))
check("chunking.py 切出 > 10 个单元", len(real) > 10, str(len(real)))
check("含 split_children", any(u.name == "split_children" for u in real))
check("含 build_turn", any(u.name == "build_turn" for u in real))

# 所有行号必须落在文件范围内
src_lines = open(os.path.join(_ROOT, "src", "chunking.py"),
                 encoding="utf-8").read().splitlines()
ok_range = all(1 <= u.start_line <= u.end_line <= len(src_lines)
               for u in real)
check("行号都在文件范围内", ok_range, f"文件 {len(src_lines)} 行")

# 切出的内容必须能对回原文
mismatch = []
for u in real:
    seg = "\n".join(src_lines[u.start_line - 1:u.end_line])
    if not seg.strip():
        mismatch.append(u.name)
check("切出的片段非空", not mismatch, str(mismatch[:3]))

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    raise SystemExit(1)
print("ALL CHECKS PASSED")
