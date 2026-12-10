"""B2：证明「故意退化 → 评估变红」。

**在临时副本里做，绝不在真实工作区。**
本机历史上曾在真实工作区做破坏性验证，把路径沙箱改成 `if False`
跑测试，窗口期内 `.env` 被写成 1 字节，所有真实 API 测试静默失效。

用法：
    python evals/verify_regression_catches.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 用当前解释器，不硬编码 venv：CI 上没有 venv/ 目录，
# 硬编码会让整个退化验证抛 FileNotFoundError。
PY = sys.executable

# 每一项： (名称, 文件, 原文, 替换成, 说明)
#
# **路径必须相对仓库根、且带 src/ 前缀。** 代码迁到 src/ 之后这里的
# 相对路径没跟着改，于是四项全部 SKIP（报「文件不存在」），
# 结果「抓到 0/0」——退化验证静默失效，而输出里只有 SKIP 一行。
# 阈值也从 run_evals.py 搬到了 evals/support/thresholds.py。
DEGRADATIONS = [
    (
        "热窗口退回 32768",
        "src/context_manager.py",
        "HOT_WINDOW_TOKENS = SUMMARIZE_AT_TOKENS",
        "HOT_WINDOW_TOKENS = 32_768",
        "历史退化：只给模型 3.1% 的上下文",
    ),
    (
        "放宽 top1 阈值",
        "evals/support/thresholds.py",
        "RETRIEVAL_MIN_TOP1 = 1.0",
        "RETRIEVAL_MIN_TOP1 = 0.5",
        "作弊：让排序变差也能过",
    ),
    (
        "放宽向量距离门槛",
        "src/cold_store.py",
        "MIN_VECTOR_CONFIDENCE = 0.96",
        "MIN_VECTOR_CONFIDENCE = 2.0",
        "作弊：什么垃圾都算相关",
    ),
    (
        "关掉 read-before-edit 保护",
        "src/tools/fs.py",
        "if existed and real not in self._read_files:",
        "if False:",
        "危险：允许盲写覆盖别人改过的文件",
    ),
]


def _make_sandbox_dir() -> str:
    """建一个用于放副本的沙箱目录。

    **重要：当前环境无法在仓库外写文件。**

    实测：`C:\\Users\\...\\Temp`、`C:\\Windows\\Temp`、`D:\\tmp` 全部
    返回 `PermissionError: [WinError 5]`。这也解释了为什么
    `tempfile.gettempdir()` 会返回 `D:\\game\\study` —— 其他候选都不可写。

    所以只能在仓库内建沙箱，但必须**严格保护**三样东西：
      - `.models`（1.1GB 模型，本机下不回来）
      - `venv`（环境）
      - `.env`（含 API key）

    保护方式：
      1. 复制时**排除**这三样（见 `_copy_repo` 的 ignore 列表）
      2. 副本里**绝不建 junction/symlink 指向真实目录**
      3. 清理走 `_safe_rmtree`，它拒绝删除仓库根目录和受保护路径
    """
    repo_real = os.path.realpath(REPO)
    path = os.path.join(repo_real, ".sandbox",
                        f"run_{os.getpid()}")
    if os.path.exists(path):
        _safe_rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def _safe_rmtree(path: str) -> None:
    """删除临时目录，但**拒绝**任何可能伤到真实工作区的操作。

    为什么需要这么小心（真实事故）
    ------------------------------
    之前为了省磁盘，用 `mklink /J` 把副本的 `venv` 和 `.models`
    指向真实目录。跑完 `shutil.rmtree(副本)` 时，
    **junction 的目标内容被一起删掉**：
      - `.models`（1.1GB 模型）清空
      - `venv` 清空
      - `.env` 变成 1 字节（导致所有真实 API 测试静默失效）

    所以这里做三重保护：
      1. 目标必须在系统临时目录下
      2. 目标不能是真实仓库（或其祖先/子目录）
      3. 逐层检查：遇到 symlink/junction 就跳过不删
    """
    real = os.path.realpath(path)
    repo_real = os.path.realpath(REPO)

    # **第一优先级：受保护路径绝不能删。**
    # 这三样是本机不可恢复的：模型下不回来、环境要重建、key 要重填。
    protected = [".models", "venv", ".env", ".git", ".agent_data"]
    for name in protected:
        p = os.path.realpath(os.path.join(repo_real, name))
        if real == p or real.startswith(p + os.sep):
            print(f"  [拒绝删除] 受保护路径：{real}")
            return

    # 其次：仓库根目录本身不能删
    if real == repo_real:
        print(f"  [拒绝删除] 这是仓库根目录：{real}")
        return

    # 再其次：只允许删 `.sandbox/` 下面的东西
    sandbox_root = os.path.realpath(os.path.join(repo_real, ".sandbox"))
    if not (real == sandbox_root
            or real.startswith(sandbox_root + os.sep)):
        print(f"  [拒绝删除] 不在 .sandbox 下：{real}")
        return

    # 逐层删除，遇到链接只删链接本身，不跟随
    for root, dirs, files in os.walk(real, topdown=False,
                                     followlinks=False):
        for name in files:
            p = os.path.join(root, name)
            try:
                if os.path.islink(p):
                    os.unlink(p)      # 只删链接
                else:
                    os.remove(p)
            except OSError:
                pass
        for name in dirs:
            p = os.path.join(root, name)
            try:
                if os.path.islink(p):
                    os.unlink(p)      # 只删链接，不进目标
                else:
                    os.rmdir(p)
            except OSError:
                pass
    try:
        os.rmdir(real)
    except OSError:
        shutil.rmtree(real, ignore_errors=True)


def run_evals(cwd: str, env: dict | None = None) -> tuple[int, str]:
    """在指定目录跑评估，返回 (退出码, 输出)。

    用**绝对路径的解释器**（真实 venv），副本里不需要有 venv。
    """
    try:
        r = subprocess.run(
            [PY, os.path.join(cwd, "evals", "run_evals.py")],
            cwd=cwd, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=1800,
            env=env,
        )
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "[超时]"


def main() -> int:
    print("=" * 72)
    print("B2：验证「故意退化 → 评估变红」")
    print("=" * 72)
    print("**所有破坏都在临时副本里做，真实工作区不动。**")
    print()

    # 沙箱放在仓库内的 `.sandbox/` 下。
    # 为什么不在系统临时目录：实测本机所有仓库外位置都返回
    # PermissionError（[WinError 5]），只有仓库内可写。
    # 代价是清理必须极小心 —— 见 `_safe_rmtree` 的三层保护。
    base = _make_sandbox_dir()
    clone = os.path.join(base, "repo")
    print(f"沙箱位置：{base}")
    print(f"复制仓库到 {clone} ...")

    # 复制仓库，**必须排除不可恢复的东西**。
    #
    # .models  —— 1.1GB 模型，本机 HuggingFace 不通，删了重下不了
    # venv     —— 环境，重建要几分钟
    # .env     —— 含 API key，丢了所有真实测试失效
    # .git     —— 副本不需要版本历史
    # .sandbox —— 避免递归复制自己
    ignore = shutil.ignore_patterns(
        "venv", ".models", ".git", ".env", ".sandbox",
        "__pycache__", "dist", "build",
        ".agent_data", "*.db", "*.db-wal", "*.db-shm",
    )
    shutil.copytree(REPO, clone, ignore=ignore)

    # 副本里没有 .env，评估集那条「.env 结构完好」会失败。
    # 写一个**假的**占位（不含真 key），让结构检查能过。
    with open(os.path.join(clone, ".env"), "w", encoding="utf-8") as f:
        f.write("DEEPSEEK_API_KEY=sk-placeholder-for-eval-only\n")

    # **不要用 junction/symlink 指向真实目录！**
    #
    # 实测事故：用 `mklink /J` 把副本的 venv/.models 指向真实目录，
    # 跑完 `shutil.rmtree(副本)` 时，**联接目标的内容被一起删掉**：
    #   - .models（1.1GB 模型）被清空
    #   - venv 被清空
    #   - .env 变成 1 字节
    # 原因是 rmtree 会跟随 junction 删除其内容。
    #
    # 正确做法：副本里**不提供** venv/.models，让它用真实路径。
    # 具体：评估脚本用绝对路径的 PY，模型缓存通过环境变量指定。
    # 这样副本里根本没有需要清理的大目录。
    # 环境：用真实 venv 的解释器（副本里没有 venv）。
    #
    # **不要设 PYTHONPATH=clone**：那会把副本目录插到 sys.path 最前，
    # 而副本里没有 site-packages，结果是 langchain_core 找不到
    # （实测 ModuleNotFoundError）。脚本自己会 sys.path.insert 项目根，
    # 靠 cwd 就够了。
    env = dict(os.environ)
    # 模型缓存指向真实位置（副本里没有 .models）
    env["FASTEMBED_CACHE_PATH"] = os.path.join(REPO, ".models",
                                               "fastembed_cache")
    # 确保不继承会干扰的环境变量
    env.pop("PYTHONPATH", None)

    print()
    print("-" * 72)
    print("基线：副本应通过")
    print("-" * 72)
    code, out = run_evals(clone, env)
    tail = [ln for ln in out.splitlines() if "全部通过" in ln or "未通过" in ln]
    print(f"  退出码 {code}  {tail[-1] if tail else ''}")
    if code != 0:
        print("  [失败] 副本基线就不通过，后面没法测。")
        print(out[-2000:])
        _safe_rmtree(base)
        return 1
    print("  [OK] 基线通过")

    results = []
    for name, rel, old, new, why in DEGRADATIONS:
        path = os.path.join(clone, rel)
        if not os.path.exists(path):
            results.append((name, None, "文件不存在"))
            continue
        orig = open(path, encoding="utf-8").read()
        if old not in orig:
            results.append((name, None, f"找不到锚点：{old[:40]!r}"))
            continue

        try:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(orig.replace(old, new, 1))
            code, out = run_evals(clone, env)
            fails = [ln.strip() for ln in out.splitlines()
                     if "×" in ln or "[FAIL]" in ln]
            results.append((name, code != 0, why,
                            fails[:3] if fails else []))
        finally:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(orig)

    print()
    print("=" * 72)
    print("结果")
    print("=" * 72)
    ok_count = 0
    for item in results:
        name, caught, why = item[0], item[1], item[2]
        fails = item[3] if len(item) > 3 else []
        if caught is None:
            print(f"  [SKIP] {name}  ({why})")
            continue
        if caught:
            ok_count += 1
            print(f"  [CAUGHT] {name}  —— {why}")
            for f in fails:
                print(f"           {f[:70]}")
        else:
            print(f"  [MISSED] {name}  —— 评估没变红！{why}")

    total = len([r for r in results if r[1] is not None])
    print()
    print(f"抓到 {ok_count}/{total}")

    # 副本基线再确认一次（破坏已还原）
    code, _ = run_evals(clone, env)
    print(f"还原后副本：退出码 {code}（应为 0）")

    _safe_rmtree(base)

    if ok_count == total and total > 0 and code == 0:
        print("\n全部退化都能被评估抓住。")
        return 0
    print("\n有退化没被抓住 —— 评估覆盖不足，需要补样本。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
