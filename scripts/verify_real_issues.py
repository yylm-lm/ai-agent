"""在真实开源项目上跑任务：修 humanize 的历史 bug。

为什么这个验证最重要
--------------------
前面 18 个任务都是**我自己构造的小项目**。无论设计得多像真的，
它们都有一个共同点：我知道 agent 能不能做，所以才那样设计。

真项目不一样：
  - 有历史包袱（兼容旧行为、i18n、类型标注）
  - 命名不是我选的
  - bug 是真实发生过的，不是我编的
  - **判定用项目自己的测试**，不是我写的断言

方法
----
对每个 issue：
  1. 克隆 humanize 到沙箱（用本地缓存，避免网络）
  2. 应用 `revert` 把源码改回「有 bug 的版本」
  3. 确认判定测试**确实失败**（否则任务无效）
  4. 让 agent 修
  5. 确认判定测试**通过**，且**没有弄坏其他测试**

第 3 步和第 5 步是关键：前后都要验证，否则「通过」可能是
因为 bug 根本没被复现。

用法
----
    .\\venv\\Scripts\\python.exe scripts\\verify_real_issues.py
    .\\venv\\Scripts\\python.exe scripts\\verify_real_issues.py --issue 346
    .\\venv\\Scripts\\python.exe scripts\\verify_real_issues.py --keep
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))
# `data` 是 evals/ 的子包，需要 evals/ 在 path 上
sys.path.insert(0, os.path.join(_ROOT, "evals"))

from paths import ENV_FILE, SANDBOX, bootstrap  # noqa: E402

bootstrap()

from dotenv import load_dotenv  # noqa: E402

# 本地仓库缓存（避免每次跑都联网）。
#
# **绝不能放在 `.sandbox/` 下面。**
# 实测踩过：开始时放在 `.sandbox/eval_repos/humanize`，
# 而评估集的 `clean_sandbox()` 会在每次 run_evals 开头清空 `.sandbox/`
# —— 于是缓存被一起删掉，重跑就变成「必须联网」，
# 网络一抖整个验证就没法做。
#
# 改成放在 `.agent_data/`（运行时数据目录，不会被清理），
# 和早先用过的 `.sandbox/eval_repos` 保持兼容：那里有就用那里。
_FALLBACK_CACHE = os.path.join(SANDBOX, "eval_repos", "humanize")
CACHE = os.path.join(
    os.path.dirname(SANDBOX), ".agent_data", "eval_repos", "humanize")
if not os.path.isdir(CACHE) and os.path.isdir(_FALLBACK_CACHE):
    CACHE = _FALLBACK_CACHE


def _which_python() -> str:
    """找出 agent 在 bash 里实际会用的 python。

    为什么不能直接用 `sys.executable`（venv 的 python）：
    agent 的 `run_command` 走 bash，PATH 上是全局 python。
    两边解释器不同 => 装的包不同 => agent 跑不了的测试，
    判定却能跑，任务就变成了不可能完成。

    **必须通过 ShellTools 探测**，不能用 `subprocess.run(shell=True)`：
    后者在 Windows 上走 cmd.exe，而 cmd 里没有 `which` 命令
    （实测 stdout 为空、returncode 1），会静默回退到 venv python，
    又把两边不一致的问题带回来。
    ShellTools 走的正是 agent 用的 bash。
    """
    try:
        from tools import ShellTools

        # **用一个一定存在的目录**（项目根），不要用 CACHE ——
        # 缓存可能还没下载（第一次跑），ShellTools 会在不存在的
        # 工作区里执行失败，于是静默回退到 venv python，
        # 又把「两边解释器不一致」的问题带回来。
        st = ShellTools(_ROOT)
        out = st.run_command("which python")
    except Exception:  # noqa: BLE001
        return sys.executable

    # 输出形如 "[stdout]\n/d/develop/Python/python"
    for line in str(out).splitlines():
        s = line.strip()
        if not (s.startswith("/") and "python" in s.lower()):
            continue
        # MSYS 路径 /d/develop/Python/python -> D:\develop\Python\python
        # 判断条件是「第 0 个字符是 /、第 1 个是盘符、第 2 个是 /」
        if len(s) > 3 and s[0] == "/" and s[2] == "/":
            # **注意 `":\\"` 里的反斜杠不能省**：只拼 `":"` 会得到
            # `D:develop\Python\python` —— 缺一个分隔符，Windows 上
            # 直接 `WinError 2 找不到文件`。实测踩过。
            drive = s[1].upper() + ":\\"
            rest = s[3:].replace("/", "\\")
            return drive + rest
    return sys.executable


# 判定测试用**和 agent 同一个解释器**（见上面的说明）。
PYTEST_PY = _which_python()


# ---------------------------------------------------------------------------
def _ensure_cache() -> None:
    """确保本地仓库缓存存在；没有就下载（带重试）。

    **不用 `git clone`，改用 HTTPS 下载 tarball。**

    实测：这台机器上 `git` 连 github 的 443 端口会超时
    （`Failed to connect ... after 21100 ms`），
    但 `Invoke-WebRequest` / `urllib` 走系统代理能通。
    也就是说 git 协议被挡了，HTTPS 下载没有。

    tarball 只需要一次 GET，比 clone 快得多，也不需要 .git 历史
    —— 而这个验证本来就不用 git 历史（只回退源码）。
    """
    if os.path.isdir(CACHE) and os.listdir(CACHE):
        return

    import tarfile
    import urllib.request

    from data.real_issues import TARBALL_URL

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tgz = CACHE.rstrip("\\/") + ".tar.gz"

    for i in range(1, 4):
        print(f"  [缓存] 第 {i} 次下载 {TARBALL_URL} ...")
        try:
            req = urllib.request.Request(
                TARBALL_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, \
                    open(tgz, "wb") as f:
                f.write(r.read())
        except Exception as exc:  # noqa: BLE001
            print(f"  [缓存] 下载失败：{type(exc).__name__}: {exc}")
            if i < 3:
                time.sleep(3)
            continue

        # 解压到临时目录，再把顶层目录改名成 CACHE
        tmp = tgz + ".d"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(tmp)
        entries = os.listdir(tmp)
        if not entries:
            print("  [缓存] 压缩包是空的")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        shutil.move(os.path.join(tmp, entries[0]), CACHE)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"  [缓存] 就绪：{CACHE}")
        return

    raise RuntimeError(
        f"无法获得仓库缓存（网络可能不可用）：{CACHE}")


def prepare_workspace(name: str) -> str:
    """把仓库复制到独立工作区。"""
    _ensure_cache()
    dst = os.path.join(SANDBOX, f"issue_{name}_{int(time.time())}")
    shutil.copytree(
        CACHE, dst,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.egg-info"))
    # humanize 的版本文件由构建工具生成，仓库里没有 —— 手动补一个
    ver = os.path.join(dst, "src", "humanize", "_version.py")
    if not os.path.isfile(ver):
        with open(ver, "w", encoding="utf-8", newline="\n") as f:
            f.write('__version__ = "0.0.0"\n')
    return dst


def apply_revert(workspace: str, issue: dict) -> bool:
    """把源码改回「有 bug 的版本」。返回是否成功。"""
    path = os.path.join(workspace, issue["src_file"])
    if not os.path.isfile(path):
        return False
    src = io.open(path, encoding="utf-8").read()

    for old, new in issue["revert"]:
        if old not in src:
            print(f"    [警告] 找不到锚点，无法回退：{old[:60]}...")
            return False
        src = src.replace(old, new, 1)

    io.open(path, "w", encoding="utf-8", newline="\n").write(src)
    return True


def run_tests(workspace: str, cmd: str, env_extra=None) -> tuple[int, str]:
    """跑判定测试，返回 (退出码, 输出)。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(workspace, "src")
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(
        cmd, shell=True, cwd=workspace, capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        timeout=300, env=env)
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    return r.returncode, out


def run_specific_tests(workspace: str, issue: dict,
                       full: bool = False) -> tuple[bool, str]:
    """跑测试。full=True 时跑整个测试文件（查有没有弄坏别人）。"""
    if full:
        cmd = f'"{PYTEST_PY}" -m pytest {issue["test_file"]} -q'
    else:
        names = " or ".join(issue.get("test_names") or [])
        if names:
            # 用 test_names 精确过滤（只跑这条 issue 的判定测试）
            cmd = (f'"{PYTEST_PY}" -m pytest {issue["test_file"]} -q '
                   f'-k "{names}"')
        else:
            # **必须替换 {test_file} 占位符** —— 实测踩过：
            # 直接把 test_cmd 原样传给 shell，pytest 收到字面量
            # `{test_file}`，报 "file or directory not found"，
            # 于是「修复后仍然失败」被误判成 agent 没修好。
            cmd = (issue["test_cmd"]
                   .replace("{test_file}", issue["test_file"])
                   .replace("python -m pytest",
                            f'"{PYTEST_PY}" -m pytest'))
    code, out = run_tests(workspace, cmd)
    return code == 0, out


# ---------------------------------------------------------------------------
def run_agent(workspace: str, issue: dict, model) -> dict:
    """让 agent 尝试修复。"""
    from langchain.agents import create_agent
    from langchain.agents.middleware import (
        HumanInTheLoopMiddleware, ToolErrorMiddleware,
    )
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command

    import agent_mvp

    tools = agent_mvp.create_coding_tools(workspace=workspace)

    agent = create_agent(
        model=model,
        tools=tools,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={"write_file": True, "patch_file": True}),
            ToolErrorMiddleware(on_error=agent_mvp.on_tool_error),
        ],
        checkpointer=MemorySaver(),
    )

    prompt = (
        f"这个项目是 python-humanize，一个把数字/时间转成人类可读文本的库。\n"
        f"项目根目录就是当前目录，源码在 src/humanize/，测试在 tests/。\n"
        f"\n"
        f"环境说明（很重要，别浪费时间试）：\n"
        f"  - 用 `python` —— **没有 python3**\n"
        f"  - pytest 已装：`python -m pytest tests/test_xxx.py -q`\n"
        f"  - 源码要能被 import，跑测试时用 `PYTHONPATH=src python -m pytest`\n"
        f"\n"
        f"有一个 bug（对应上游 issue #{issue['issue']}）：\n"
        f"{issue['symptom']}\n"
        f"\n"
        f"请定位原因并修好。改完请自己跑测试确认修复有效，"
        f"并确认没有弄坏其他已有测试。\n"
        f"不要改测试文件。"
    )

    cfg = {"configurable": {"thread_id": f"issue-{issue['issue']}"},
           "recursion_limit": agent_mvp.MAX_TOOL_ROUNDS}
    ctx = agent_mvp.Context(user_id="issue-runner")

    result = {"tool_calls": [], "seconds": 0.0, "error": ""}
    start = time.time()

    def _collect() -> None:
        """从 checkpoint 里收集工具调用。

        **不能只依赖 invoke 的返回值** —— 实测：抛 GraphRecursionError 时
        异常直接冒出来，返回值根本不存在，于是「工具 0 次」，
        完全看不出 agent 到底做了什么。
        checkpoint 里始终有最新状态，从那儿读。
        """
        try:
            state = agent.get_state(cfg)
            msgs = (state.values or {}).get("messages", [])
        except Exception:  # noqa: BLE001
            return
        for m in msgs:
            for tc in (getattr(m, "tool_calls", None) or []):
                args = tc.get("args") or {}
                brief = args.get("path") or args.get("command") or ""
                entry = f"{tc.get('name')}({str(brief)[:36]})"
                if entry not in result["tool_calls"]:
                    result["tool_calls"].append(entry)

    try:
        out = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config=cfg, context=ctx)

        approving = 0
        while True:
            state = agent.get_state(cfg)
            if not state.next:
                break
            approving += 1
            if approving > 30:
                result["error"] = "审批循环超过 30 次"
                break
            try:
                pending = len(agent_mvp._pending_writes(state))
            except Exception:  # noqa: BLE001
                pending = 1
            out = agent.invoke(
                Command(resume={"decisions": [
                    {"type": "approve"} for _ in range(max(1, pending))
                ]}),
                config=cfg, context=ctx)

        _collect()
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        # **异常也要收集**：递归超限时最需要知道它做了什么
        _collect()
    result["seconds"] = round(time.time() - start, 1)
    return result


# ---------------------------------------------------------------------------
def run_one(issue: dict, model, keep: bool = False) -> dict:
    """跑一个 issue，返回结果。"""
    r = {
        "issue": issue["issue"],
        "title": issue["title"],
        "passed": False,
        "note": "",
        "seconds": 0.0,
        "tool_calls": [],
        "error": "",
    }

    workspace = prepare_workspace(str(issue["issue"]))
    try:
        # ① 回退修复
        if not apply_revert(workspace, issue):
            r["note"] = "回退失败（锚点找不到）"
            return r

        # ② **必须确认 bug 已复现**
        ok_before, out_before = run_specific_tests(workspace, issue)
        if ok_before:
            r["note"] = ("回退后测试仍然通过 —— bug 没复现，"
                         "这个任务无效")
            print(f"    [无效] 回退后测试还通过：{out_before[:150]}")
            return r
        print(f"    bug 已复现（测试失败）")

        # ③ 让 agent 修
        agent = run_agent(workspace, issue, model)
        r["tool_calls"] = agent["tool_calls"]
        r["seconds"] = agent["seconds"]
        r["error"] = agent["error"]

        # ④ 判定
        ok_after, out_after = run_specific_tests(workspace, issue)
        # ⑤ **必须确认没弄坏其他测试**
        ok_full, out_full = run_specific_tests(workspace, issue, full=True)

        if ok_after and ok_full:
            r["passed"] = True
            r["note"] = "修复成功且未破坏其他测试"
        elif ok_after and not ok_full:
            r["note"] = f"目标测试过了，但弄坏了别的：{out_full[-200:]}"
        else:
            r["note"] = f"仍然失败：{out_after[-200:]}"
    finally:
        if keep:
            r["note"] += f"（工作区保留：{workspace}）"
        else:
            shutil.rmtree(workspace, ignore_errors=True)

    return r


def main() -> int:
    ap = argparse.ArgumentParser(description="真项目 issue 验证")
    ap.add_argument("--issue", type=int, default=0, help="只跑指定 issue")
    ap.add_argument("--keep", action="store_true", help="保留工作区")
    args = ap.parse_args()

    from data.real_issues import REAL_ISSUES

    load_dotenv(ENV_FILE)
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        print("[失败] .env 里没有 DEEPSEEK_API_KEY")
        return 1

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model="deepseek-flash", api_key=key,
        base_url="https://api.deepseek.com",
        timeout=120, max_retries=2,
    )

    issues = REAL_ISSUES
    if args.issue:
        issues = [i for i in issues if i["issue"] == args.issue]
        if not issues:
            print(f"[失败] 没有 issue #{args.issue}")
            return 1

    print("=" * 74)
    print(f"真项目 issue 验证：{len(issues)} 个（humanize）")
    print("=" * 74)

    results = []
    for i, issue in enumerate(issues, 1):
        print()
        print(f"[{i}/{len(issues)}] issue #{issue['issue']}  {issue['title']}")
        r = run_one(issue, model, keep=args.keep)
        results.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  {mark}  {r['seconds']}s  工具 {len(r['tool_calls'])} 次")
        if r["note"]:
            print(f"        {r['note']}")
        if r["error"]:
            print(f"        错误：{r['error']}")

    passed = sum(1 for r in results if r["passed"])
    print()
    print("=" * 74)
    print("汇总")
    print("=" * 74)
    print(f"  通过 {passed}/{len(results)}")
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  #{r['issue']:<6} {mark:<6} {r['seconds']:<7}s "
              f"{r['title']}")

    out_path = os.path.join(SANDBOX, "real_issues_result.json")
    try:
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"passed": passed, "total": len(results),
                       "results": results}, f,
                      ensure_ascii=False, indent=2)
        print(f"\n结果已存：{out_path}")
    except OSError as exc:
        print(f"[警告] 存档失败：{exc}")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
