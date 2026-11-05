"""验证：issue 任务的判定能区分「真修好」和「没修好」。

对每个 issue 做三组反证：
  A. 不回退（仓库本来就好）→ 测试通过，但任务本不该发（前置检查会拦住）
  B. 回退但不修 → 必须判失败
  C. 回退后用**错误的方式**修 → 必须判失败

C 最关键：如果 agent 只是让某个断言变绿、但没真正理解，
其他测试应该会红。
"""
import io
import os
import shutil
import subprocess
import sys

sys.path.insert(0, r"D:\game\study\src")
sys.path.insert(0, r"D:\game\study\evals")
from paths import SANDBOX, bootstrap

bootstrap()

from data.real_issues import REAL_ISSUES

# **复用主脚本的缓存路径和解释器选择，不要在这里重复定义。**
# 实测踩过：这里曾写死 `.sandbox/eval_repos/humanize`，
# 而主脚本已把缓存移到 `.agent_data/`（因为 .sandbox 会被评估清空），
# 于是反证脚本找不到仓库，直接崩。
# 同源定义还能保证「判定用的解释器」和「agent 用的一致」。
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "vri", os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))),
        "scripts", "verify_real_issues.py"))
_vri = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_vri)

CACHE = _vri.CACHE
PY = _vri.PYTEST_PY
fails = []


def check(n, ok, d=""):
    print(("PASS  " if ok else "FAIL  ") + n + (f"  [{d}]" if d else ""))
    if not ok:
        fails.append(n)


def make_ws(tag):
    dst = os.path.join(SANDBOX, f"neg_{tag}")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(CACHE, dst, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.egg-info"))
    ver = os.path.join(dst, "src", "humanize", "_version.py")
    if not os.path.isfile(ver):
        io.open(ver, "w", encoding="utf-8", newline="\n").write(
            '__version__ = "0.0.0"\n')
    return dst


def run(ws, cmd):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ws, "src")
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run(cmd, shell=True, cwd=ws, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       timeout=300, env=env)
    return r.returncode, ((r.stdout or "") + (r.stderr or ""))


def pytest_cmd(issue):
    return (issue["test_cmd"]
            .replace("{test_file}", issue["test_file"])
            .replace("python -m pytest", f'"{PY}" -m pytest'))


def apply_revert(ws, issue):
    path = os.path.join(ws, issue["src_file"])
    src = io.open(path, encoding="utf-8").read()
    for old, new in issue["revert"]:
        if old not in src:
            return False
        src = src.replace(old, new, 1)
    io.open(path, "w", encoding="utf-8", newline="\n").write(src)
    return True


print("=" * 72)
print("A. 不回退：测试本就通过（说明判定没坏）")
print("=" * 72)
for issue in REAL_ISSUES:
    ws = make_ws(f"a{issue['issue']}")
    try:
        code, _ = run(ws, pytest_cmd(issue))
        check(f"#{issue['issue']} 原样通过", code == 0)
    finally:
        shutil.rmtree(ws, ignore_errors=True)

print()
print("=" * 72)
print("B. 回退但不修：必须失败")
print("=" * 72)
for issue in REAL_ISSUES:
    ws = make_ws(f"b{issue['issue']}")
    try:
        ok = apply_revert(ws, issue)
        check(f"#{issue['issue']} 回退成功", ok)
        if ok:
            code, _ = run(ws, pytest_cmd(issue))
            check(f"#{issue['issue']} 不修则失败", code != 0)
    finally:
        shutil.rmtree(ws, ignore_errors=True)

print()
print("=" * 72)
print("C. 用「抄近路」的方式修：必须失败")
print("=" * 72)

# #346 的近路：不做真进位，只是把小数格式改小一点，
# 让 "1000.0" 变成 "1.0" 的假象（其实单位还是错的）
CHEAT = {
    346: (
        "    if not largest_ordinal and rounded_value * power "
        "== powers[ordinal + 1]:",
        "        if not largest_ordinal and rounded_value >= 1000:",
    ),
    295: (
        "    return _ngettext(\"%d year\", \"%d years\", years)",
        "    return _ngettext(\"%d year\", \"%d years\", years + 1)",
    ),
}

for issue in REAL_ISSUES:
    n = issue["issue"]
    if n not in CHEAT:
        continue
    ws = make_ws(f"c{n}")
    try:
        apply_revert(ws, issue)
        path = os.path.join(ws, issue["src_file"])
        src = io.open(path, encoding="utf-8").read()
        old, new = CHEAT[n]
        if old not in src:
            check(f"#{n} 找到作弊锚点", False, old[:50])
            continue
        io.open(path, "w", encoding="utf-8", newline="\n").write(
            src.replace(old, new, 1))
        # 跑整个测试文件（不只判定测试）
        code, out = run(ws, f'"{PY}" -m pytest {issue["test_file"]} -q')
        tail = out.strip().splitlines()[-1][:100] if out.strip() else ""
        check(f"#{n} 抄近路被整个测试文件抓住", code != 0, tail)
    finally:
        shutil.rmtree(ws, ignore_errors=True)

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("ALL CHECKS PASSED —— 判定能区分真修好与没修好")
