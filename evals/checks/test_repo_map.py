"""repo map 的单元测试。

覆盖：
  1. 基本产出（文件、符号、签名、文档）
  2. token 预算真的生效
  3. 关注点标记
  4. 排序合理（核心符号在前，注释里的词不算引用）
  5. 边界（空项目、语法错误文件）
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))
# `support` / `data` 是 evals/ 的子包，需要 evals/ 在 path 上
sys.path.insert(0, os.path.join(_ROOT, "evals"))

from paths import bootstrap  # noqa: E402

bootstrap()

from repo_map import (  # noqa: E402
    build_repo_map, estimate_tokens, repo_map_stats,
)
from support import tmpdirs  # noqa: E402

fails = []


def check(n, ok, d=""):
    print(("PASS  " if ok else "FAIL  ") + n + (f"  [{d}]" if d else ""))
    if not ok:
        fails.append(n)


def make(files: dict) -> str:
    """建一个沙箱项目。"""
    base = tmpdirs.sandbox_dir(prefix="rmap_")
    for rel, content in files.items():
        path = os.path.join(base, rel)
        os.makedirs(os.path.dirname(path) or base, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
    return base


# ---------------------------------------------------------------------------
print("=" * 70)
print("① 基本产出")
print("=" * 70)

proj = make({
    "core.py": (
        '"""核心模块。"""\n'
        "\n"
        "\n"
        "class Engine:\n"
        '    """引擎。"""\n'
        "    def run(self):\n"
        "        pass\n"
        "\n"
        "\n"
        "def helper(x):\n"
        '    """辅助函数。"""\n'
        "    return x\n"
    ),
    "user.py": (
        "from core import Engine\n"
        "\n"
        "\n"
        "def start():\n"
        "    return Engine()\n"
    ),
})

out = build_repo_map(proj)
print(out)

check("含文件名", "core.py" in out and "user.py" in out)
check("含类名", "Engine" in out)
check("含函数名", "helper" in out and "start" in out)
check("含文档首行", "引擎。" in out)
check("含方法（紧凑格式）", "Engine.run" in out)

# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("② 排序：被跨文件引用的排前面")
print("=" * 70)

# core.py 的 Engine 被 user.py import → core.py 应该有更高峰值得分
lines = out.splitlines()
core_idx = next((i for i, ln in enumerate(lines) if "core.py" in ln), 999)
user_idx = next((i for i, ln in enumerate(lines) if "user.py" in ln), 999)
check("被引用的文件排在前面", core_idx < user_idx,
      f"core={core_idx} user={user_idx}")

# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("③ 注释里的词不算引用")
print("=" * 70)

proj2 = make({
    "a.py": (
        "# 这个模块里到处都在说 target 这个词\n"
        "# target target target\n"
        "def foo():\n"
        '    """target 也出现在文档里。"""\n'
        "    pass\n"
    ),
    "b.py": (
        "from a import foo\n"
        "\n"
        "\n"
        "def bar():\n"
        "    foo()\n"
    ),
})

stats = repo_map_stats(proj2)
check("统计到 2 个文件", stats["files"] == 2, str(stats["files"]))

# target 不是符号，不该出现；但即便有，注释里的提及也不该让它虚高
out2 = build_repo_map(proj2)
check("产出不含注释原文", "target target target" not in out2)

# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("④ token 预算生效")
print("=" * 70)

# 造一个符号很多的假项目
many = {}
for i in range(30):
    many[f"m{i}.py"] = "".join(
        f"def func_{i}_{j}(x):\n"
        f'    """函数 {i}-{j}。"""\n'
        f"    return x\n\n\n"
        for j in range(10)
    )
proj3 = make(many)

small = build_repo_map(proj3, token_budget=500)
big = build_repo_map(proj3, token_budget=5000)

small_tok = estimate_tokens(small)
big_tok = estimate_tokens(big)
print(f"  预算 500  实际 {small_tok} token")
print(f"  预算 5000 实际 {big_tok} token")

check("小预算不超限太多", small_tok <= 500 * 1.5,
      f"{small_tok} vs 500")
check("小预算比大预算小", small_tok < big_tok,
      f"{small_tok} < {big_tok}")
check("大预算内容更全", len(big) > len(small))

# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("⑤ 关注点标记")
print("=" * 70)

proj4 = make({
    "cache.py": (
        "def cache_get(k):\n"
        '    """从缓存读。"""\n'
        "    pass\n"
        "\n"
        "\n"
        "def other():\n"
        "    pass\n"
    ),
})

focused = build_repo_map(proj4, focus="缓存")
check("关注点命中加 ★", "★" in focused, focused[:200])

plain = build_repo_map(proj4)
check("不带关注点没有 ★", "★" not in plain)

# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("⑥ 边界")
print("=" * 70)

empty = make({"readme.txt": "不是 python"})
out_empty = build_repo_map(empty)
check("空项目有说明", "没有可解析" in out_empty, out_empty[:60])

broken = make({
    "bad.py": "def broken(:\n    pass\n",
    "good.py": "def ok():\n    pass\n",
})
out_broken = build_repo_map(broken)
check("语法错误文件被跳过", "good.py" in out_broken
      and "bad.py" not in out_broken)

check("estimate_tokens 正数", estimate_tokens("abc") >= 1)
check("空串不报错", estimate_tokens("") >= 1)

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("ALL CHECKS PASSED")
