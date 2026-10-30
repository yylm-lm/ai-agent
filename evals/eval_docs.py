"""A5：文档一致性检查（可重复执行）。

检查项：
  1. ARCHITECTURE.md 章节号连续且唯一
  2. run_evals.py 里 [N/M] 的 M 全部一致
  3. 三份文档提到的套件数一致
  4. 工具表里的工具名都真实存在
  5. 文档提到的文件都存在
"""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

fails = []


def check(n, ok, d=""):
    print(("PASS  " if ok else "FAIL  ") + n + (f"  [{d}]" if d else ""))
    if not ok:
        fails.append(n)


def read(name):
    with open(os.path.join(REPO, name), encoding="utf-8") as f:
        return f.read()


arch = read("ARCHITECTURE.md")
readme = read("README.md")
agents = read("AGENTS.md")

# ---------- ① 章节号 ----------
print("=" * 70)
print("① 章节编号")
print("=" * 70)
# 去掉代码块，避免把示例里的 ## 当成章节
no_code = re.sub(r"```.*?```", "", arch, flags=re.DOTALL)
nums = [int(m.group(1)) for m in
        re.finditer(r"^## (\d+)\.", no_code, re.MULTILINE)]
print(f"  章节: {nums}")
check("章节号连续", nums == list(range(1, len(nums) + 1)), str(nums))
check("无重复", len(nums) == len(set(nums)), str(len(nums)))
last = nums[-1] if nums else 0
check("最后一节是总览",
      "一句话总览" in arch.split(f"## {last}.")[-1][:200], f"第 {last} 节")

# ---------- ② 套件编号 ----------
print()
print("=" * 70)
print("② 套件编号")
print("=" * 70)
run_src = read(os.path.join("evals", "run_evals.py"))
# 桌面 app 套件的标签在另一个文件里，也要扫
desk_src = read(os.path.join("evals", "eval_desktop_app.py"))
denoms = set(re.findall(r'\[(\d+)/(\d+)\]', run_src + desk_src))
if denoms:
    d_set = {d for _, d in denoms}
    n_set = {int(n) for n, _ in denoms}
    print(f"  分母集合: {d_set}  编号: {sorted(n_set)}")
    check("分母一致", len(d_set) == 1, str(d_set))
    if len(d_set) == 1:
        total = int(next(iter(d_set)))
        # 只要求**编号集合完整**，不要求源码里的先后顺序 ——
        # 套件在文件里的位置是历史累积的，与实际执行顺序无关。
        # 真正决定顺序的是 main() 里的调用列表。
        check("编号覆盖 1..N", n_set == set(range(1, total + 1)),
              f"{min(n_set)}..{max(n_set)} / {total}")

    # 执行顺序必须与编号一致（这才是用户看到的顺序）
    calls = re.findall(r"^\s+(eval_\w+)\(r\)", run_src, re.MULTILINE)
    print(f"  main() 里调用 {len(calls)} 个套件")
    check("调用数等于分母", len(calls) == int(next(iter(d_set))),
          f"{len(calls)} vs {next(iter(d_set))}")
else:
    check("找到套件编号", False, "一个都没有")

# ---------- ③ 套件数一致 ----------
print()
print("=" * 70)
print("③ 文档里的套件数")
print("=" * 70)
r = subprocess.run(
    [os.path.join(REPO, "venv", "Scripts", "python.exe"),
     os.path.join(REPO, "evals", "run_evals.py")],
    cwd=REPO, capture_output=True, text=True, encoding="utf-8",
    errors="replace", timeout=1800)
m = re.search(r"全部通过：(\d+)/(\d+)", r.stdout or "")
actual = int(m.group(2)) if m else 0
print(f"  实际: {actual} 套件")
check("评估全过", r.returncode == 0, f"exit={r.returncode}")

readme_nums = re.findall(r"(\d+)\s*个套件", readme)
for n in readme_nums:
    check(f"README 写 {n} 与实际一致", int(n) == actual, f"实际 {actual}")

# ---------- ④ 工具表 ----------
print()
print("=" * 70)
print("④ 工具表与实现一致")
print("=" * 70)
import agent_mvp

real_tools = {t.name for t in agent_mvp.create_coding_tools()}
print(f"  实际工具: {len(real_tools)} 个")

# 从 AGENTS.md 的工具表里抽 `工具名`
table_rows = re.findall(r"^\|\s*`([a-z_]+)`", agents, re.MULTILINE)
missing = [t for t in table_rows if t not in real_tools]
check("AGENTS 工具表里的工具都存在", not missing, str(missing))

# ---------- ⑤ 文档提到的文件 ----------
print()
print("=" * 70)
print("⑤ 文档引用的文件存在")
print("=" * 70)

# 已知的真实文件（文档里会用短名引用）
KNOWN = {
    "agent_mvp.py", "context_manager.py", "cold_store.py",
    "chunking.py", "hybrid_retrieval.py", "rolling_state.py",
    "tools_fs.py", "tools_shell.py", "tools_git.py",
    "code_chunking.py", "code_index.py", "server.py",
    "app_settings.py", "graph.py",
}
# 文档里的**示例路径**，不是真实文件。排除掉再检查。
EXAMPLE_PATHS = {
    "a/b/deep.py", "a/mid.py", "top.py", "a.py", "b.py",
    "test_x.py", "src/main.py", "x.py", "foo.py",
}

refs = set()
for text in (arch, readme, agents):
    refs |= set(re.findall(r"`([\w/]+\.py)`", text))
refs = {r for r in refs if (r in KNOWN or "/" in r)} - EXAMPLE_PATHS

missing_files = [r for r in sorted(refs)
                 if not os.path.exists(os.path.join(REPO, r))]
print(f"  引用 {len(refs)} 个文件")
check("引用的文件都存在", not missing_files, str(missing_files[:5]))

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("ALL DOC CHECKS PASSED")
