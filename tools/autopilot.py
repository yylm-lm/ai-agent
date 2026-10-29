"""无人值守运行的控制器：单步执行、自动回滚、日志留痕。

为什么需要
----------
GLM 在 global/自动模式下连续跑时，有两件事必须有外部机制兜住：

1. **一步做完必须验证**，不能让它在红的评估上继续往下做
2. **做坏了要能退回**，不能把仓库搞成一团乱麻

这个脚本不依赖 GLM 自觉 —— 它由**外层循环**调用，
每一步都独立判断「这一步是否真的做成了」。

用法
----
    # 跑一次完整校验（评估 + 冻结阈值 + git 状态）
    python tools/autopilot.py verify

    # 开始一个步骤：打快照点
    python tools/autopilot.py begin A1

    # 结束一个步骤：校验 + 通过则提交 / 失败则回滚
    python tools/autopilot.py end A1 --message "Add AST code chunking"

    # 看当前状态
    python tools/autopilot.py status

    # 放弃当前步骤，回到快照点
    python tools/autopilot.py rollback

设计原则
--------
- **只用 git 做回滚**，不自己造备份格式（git 已经可靠）
- **回滚用 git stash + reset --hard 到快照 commit**，
  并且**保留快照之后的提交历史**（用 branch 标记，不丢数据）
- **失败时打印足够诊断信息**，让外层循环能把日志喂回 GLM
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_FILE = os.path.join(REPO, ".autopilot_state.json")
PYTHON = os.path.join(REPO, "venv", "Scripts", "python.exe")
EVALS = os.path.join(REPO, "evals", "run_evals.py")
GUARD = os.path.join(REPO, "evals", "guard_frozen.py")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """跑一条 git 命令。

    **不用 `subprocess.run(check=True)`**：git 会把警告
    （如 "LF will be replaced by CRLF"）写到 stderr，
    而 `check=True` 只看返回码 —— 但某些 Python 版本上
    `CalledProcessError` 的触发与输出捕获组合会误报
    （实测 `git add -A` 返回 0 却抛了 128）。
    所以这里自己判返回码，失败时抛出带完整输出的异常。
    """
    proc = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if check and proc.returncode != 0:
        detail = ((proc.stdout or "") + (proc.stderr or "")).strip()
        raise RuntimeError(
            f"git {' '.join(args)} 失败（退出码 {proc.returncode}）：\n{detail[:800]}"
        )
    return proc


def run_py(script: str, timeout: int = 900) -> tuple[int, str]:
    """跑一个 Python 脚本，返回 (退出码, 输出尾部)。"""
    try:
        r = subprocess.run(
            [PYTHON, script], cwd=REPO, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        out = (r.stdout or "") + (r.stderr or "")
        return r.returncode, out
    except subprocess.TimeoutExpired:
        return 124, f"[超时] {script} 超过 {timeout} 秒"
    except Exception as exc:  # noqa: BLE001
        return 125, f"[无法执行] {type(exc).__name__}: {exc}"


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            pass
    return {"current": None, "steps": []}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def head_sha() -> str:
    return git("rev-parse", "HEAD").stdout.strip()


def worktree_dirty() -> bool:
    """工作区是否有**需要关心的**未提交改动。

    必须排除状态文件本身 —— 它是 autopilot 自己写的，
    不算「代码改动」。否则会出现死循环：
        rollback → 状态文件变脏 → begin 被拒 → 卡死
    实测踩过这个 bug：回滚后永远无法开始新步骤。
    """
    out = git("status", "--porcelain").stdout
    for line in out.splitlines():
        path = line[3:].strip()
        if not path:
            continue
        if os.path.basename(path) == os.path.basename(STATE_FILE):
            continue
        return True
    return False


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
def verify(verbose: bool = True) -> tuple[bool, list[str]]:
    """完整校验：评估集 + 冻结阈值 + 仓库卫生。

    返回 (是否通过, 问题列表)。
    """
    problems: list[str] = []

    # 1. 冻结阈值（先跑：它最快，且能立刻发现「降标准」）
    code, out = run_py(GUARD, timeout=120)
    if code != 0:
        problems.append("冻结阈值被改动")
        if verbose:
            print(out[-3000:])

    # 2. 完整评估集
    code, out = run_py(EVALS, timeout=1800)
    if code != 0:
        # 只摘出失败行，避免日志过长
        fails = [
            ln.strip() for ln in out.splitlines()
            if "×" in ln or "[FAIL]" in ln or "未通过" in ln
        ]
        problems.append("评估集未通过")
        if verbose:
            print("\n".join(fails[:40]) or out[-3000:])

    # 3. 仓库卫生：不能留临时文件
    dirty = git("status", "--porcelain").stdout
    suspicious = []
    for line in dirty.splitlines():
        path = line[3:].strip()
        base = os.path.basename(path)
        # 状态文件是 autopilot 自己写的，不算污染
        if base == os.path.basename(STATE_FILE):
            continue
        # 临时脚本 / 测试残留
        if base.startswith("_") or base.endswith(".tmp"):
            suspicious.append(path)
        # 运行时数据
        if ".agent_data" in path or base.endswith(".db"):
            suspicious.append(path)
    if suspicious:
        problems.append(f"仓库里有临时文件：{suspicious[:5]}")

    # 4. 不能有密钥
    diff = git("diff", "HEAD").stdout
    import re

    if re.search(r"sk-[A-Za-z0-9]{20,}", diff):
        problems.append("diff 里出现疑似真实 API key")

    return (not problems), problems


# ---------------------------------------------------------------------------
# 命令
# ---------------------------------------------------------------------------
def cmd_status(args) -> int:
    state = load_state()
    print(f"仓库      : {REPO}")
    print(f"HEAD      : {head_sha()[:8]}")
    print(f"工作区    : {'有未提交改动' if worktree_dirty() else '干净'}")
    print(f"当前步骤  : {state.get('current') or '（无）'}")

    steps = state.get("steps", [])
    if steps:
        print(f"已完成    : {len(steps)} 步")
        for s in steps[-5:]:
            mark = "OK " if s.get("ok") else "BAD"
            print(f"  [{mark}] {s.get('name'):12} "
                  f"{s.get('commit', '')[:8]}  {s.get('message', '')[:40]}")
    return 0


def cmd_verify(args) -> int:
    print("=" * 68)
    print("校验中（评估约 45 秒 + 冻结阈值）")
    print("=" * 68)
    start = time.perf_counter()
    ok, problems = verify()
    elapsed = time.perf_counter() - start

    print()
    print(f"耗时 {elapsed:.1f} 秒")
    if ok:
        print("[通过] 可以继续下一步")
        return 0
    print("[未通过]")
    for p in problems:
        print(f"  - {p}")
    return 1


def cmd_begin(args) -> int:
    state = load_state()
    if state.get("current"):
        print(f"[拒绝] 已有进行中的步骤：{state['current']}")
        print("  先 end 或 rollback。")
        return 2

    if worktree_dirty():
        print("[拒绝] 工作区有未提交改动，先处理干净再开始新步骤：")
        print(git("status", "--short").stdout)
        return 2

    sha = head_sha()
    state["current"] = {"name": args.name, "base": sha,
                        "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_state(state)
    print(f"[开始] {args.name}  基线 {sha[:8]}")
    print("  做完后跑：python tools/autopilot.py end "
          f"{args.name} --message \"...\"")
    return 0


def cmd_end(args) -> int:
    state = load_state()
    cur = state.get("current")
    if not cur:
        print("[拒绝] 没有进行中的步骤，先 begin。")
        return 2

    print("=" * 68)
    print(f"结束步骤：{cur['name']}")
    print("=" * 68)

    ok, problems = verify()
    if not ok:
        print()
        print("[失败] 校验未通过，**不提交**：")
        for p in problems:
            print(f"  - {p}")
        print()
        print("选择：")
        print("  1. 修好后再跑 end（改动会保留）")
        print("  2. python tools/autopilot.py rollback   （丢弃这一步的改动）")
        cur["ok"] = False
        cur["problems"] = problems
        state["current"] = cur
        save_state(state)
        return 1

    # 通过 → 提交
    if not worktree_dirty():
        print("[提示] 没有改动需要提交（这一步可能什么都没做）")

    msg = args.message or f"Step {cur['name']}"
    git("add", "-A")
    commit = git("commit", "-m", msg, check=False)
    if commit.returncode != 0 and "nothing to commit" not in (
            commit.stdout + commit.stderr):
        print("[失败] 提交失败：")
        print(commit.stdout + commit.stderr)
        return 1

    new_sha = head_sha()
    state.setdefault("steps", []).append({
        "name": cur["name"], "base": cur["base"], "commit": new_sha,
        "message": msg, "ok": True,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    state["current"] = None
    save_state(state)

    print(f"[完成] {cur['name']}  提交 {new_sha[:8]}")
    print(f"  下一步：python tools/autopilot.py begin <下一个>")
    return 0


def cmd_rollback(args) -> int:
    state = load_state()
    cur = state.get("current")
    if not cur:
        print("[拒绝] 没有进行中的步骤。")
        return 2

    base = cur["base"]
    print(f"[回滚] {cur['name']} → {base[:8]}")

    # 保留改动到 stash（万一要找回），再硬回退
    if worktree_dirty():
        stash = git("stash", "push", "-u", "-m",
                    f"autopilot-rollback-{cur['name']}", check=False)
        if stash.returncode == 0:
            print(f"  改动已存入 stash：autopilot-rollback-{cur['name']}")
        else:
            print("  [警告] stash 失败，改动会丢失")

    # 如果这一步已经产生了提交，回到 base
    cur_sha = head_sha()
    if cur_sha != base:
        # 用 branch 标记，防止丢失（不删历史）
        tag = f"autopilot-dropped-{cur['name']}-{cur_sha[:8]}"
        git("branch", tag, cur_sha, check=False)
        print(f"  已打分支标记：{tag}（提交未丢，可事后查看）")
        git("reset", "--hard", base, check=False)
        print(f"  已回到 {base[:8]}")

    state.setdefault("steps", []).append({
        "name": cur["name"], "base": base, "commit": None,
        "message": "ROLLED BACK", "ok": False,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    state["current"] = None
    save_state(state)

    print("[完成] 已回滚，可以重新开始这一步")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="无人值守运行控制器")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="看当前状态").set_defaults(func=cmd_status)
    sub.add_parser("verify", help="跑一次完整校验").set_defaults(
        func=cmd_verify)

    b = sub.add_parser("begin", help="开始一个步骤")
    b.add_argument("name")
    b.set_defaults(func=cmd_begin)

    e = sub.add_parser("end", help="结束步骤：校验 + 提交/拒绝")
    e.add_argument("name")
    e.add_argument("--message", default="")
    e.set_defaults(func=cmd_end)

    sub.add_parser("rollback", help="回滚当前步骤").set_defaults(
        func=cmd_rollback)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
