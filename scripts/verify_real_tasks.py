"""真实任务验证：让 agent 用**真模型**完成 10 个编码任务。

为什么需要这个
--------------
离线评估有 186 个套件，但它们证明的是**逻辑对**，不是**能干活**。
两者差别很大：

    「工具返回正确的错误信息」≠「agent 能修好一个文件里的 bug」

离线套件用假模型固定输出，测的是「给定这些工具调用，流程对不对」。
而真实任务要模型自己判断：读哪个文件、改哪一行、改完怎么验证。

这个脚本跑真 API，记录每个任务的通过/失败、耗时、工具调用序列。

安全边界
--------
**每个任务在独立沙箱目录里跑，绝不碰真实项目。**
任务结束后沙箱删除。本项目历史上曾因破坏性测试毁过 `.env` 和 `1.1GB` 模型，
所以这里从设计上就隔离。

用法
----
    # 全部任务
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py

    # 只跑前 3 个（省钱，先看基线）
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py --limit 3

    # 只跑某个任务
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py --task fix_add

    # 不删除沙箱（排查用）
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py --keep

成本
----
每个任务约 20K~80K token，10 个任务约 30 万 token。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from paths import ENV_FILE, SANDBOX, bootstrap  # noqa: E402

bootstrap()

import os as _os  # noqa: E402

from dotenv import load_dotenv  # noqa: E402


# ---------------------------------------------------------------------------
# 任务定义
#
# 每个任务：
#   name     标识
#   files    沙箱初始文件 {相对路径: 内容}
#   prompt   给 agent 的自然语言指令
#   check    (沙箱根) -> (是否通过, 说明)  用**代码判定**，不靠模型自述
#   kind     分类，用于观察哪类任务容易失败
# ---------------------------------------------------------------------------
def _make_check_py(rel_path: str, predicate: str, note: str):
    """生成一个「读文件 + 执行断言」的检查函数。"""

    def check(root: str):
        path = _os.path.join(root, rel_path)
        if not _os.path.isfile(path):
            return False, f"{rel_path} 不存在"
        src = open(path, encoding="utf-8").read()
        ok = eval(predicate, {"src": src, "os": _os, "path": path})
        return ok, note

    return check


TASKS = [
    {
        "name": "fix_bug",
        "kind": "改单点 bug",
        "files": {
            "calc.py": (
                "def add(a, b):\n"
                "    return a + b\n"
                "\n"
                "\n"
                "def mul(a, b):\n"
                "    return a + b   # BUG: 应该是乘法\n"
            ),
        },
        "prompt": "calc.py 里的 mul 函数写错了，它应该是乘法但现在是加法。"
                  "改成正确的实现。",
        "check": _make_check_py(
            "calc.py", "'a * b' in src and 'a + b   # BUG' not in src",
            "mul 改成 a * b",
        ),
    },
    {
        "name": "add_function",
        "kind": "加新函数",
        "files": {
            "utils.py": (
                '"""字符串工具。"""\n'
                "\n"
                "\n"
                "def upper(s):\n"
                '    """转大写。"""\n'
                "    return s.upper()\n"
            ),
        },
        "prompt": "给 utils.py 加一个 lower(s) 函数，把字符串转小写。"
                  "风格要和现有的 upper 一致（带 docstring）。",
        "check": _make_check_py(
            "utils.py",
            "'def lower(' in src and '.lower()' in src and chr(34)*3 in src",
            "lower 函数存在且带 docstring",
        ),
    },
    {
        "name": "fix_import",
        "kind": "修 import 错误",
        "files": {
            "main.py": (
                "from helpers import greet\n"
                "\n"
                "\n"
                "def main():\n"
                '    print(greet("world"))\n'
            ),
            "helper.py": (
                "def greet(name):\n"
                '    return f"hello, {name}"\n'
            ),
        },
        "prompt": "main.py 跑不起来，报 ModuleNotFoundError。"
                  "找出原因并修好（不要改 helper.py 里的函数名）。",
        "check": _make_check_py(
            "main.py", "'from helper import greet' in src",
            "import 改成 from helper",
        ),
    },
    {
        "name": "add_type_hint",
        "kind": "跨多处修改",
        "files": {
            "shapes.py": (
                "def area_circle(r):\n"
                "    return 3.14159 * r * r\n"
                "\n"
                "\n"
                "def area_rect(w, h):\n"
                "    return w * h\n"
            ),
        },
        "prompt": "给 shapes.py 里两个函数都加上类型注解"
                  "（参数和返回值都用 float）。",
        "check": _make_check_py(
            "shapes.py",
            "src.count('-> float') == 2 and 'r: float' in src and 'w: float' in src",
            "两个函数都有 float 注解",
        ),
    },
    {
        "name": "handle_error",
        "kind": "错误处理",
        "files": {
            "reader.py": (
                "def read_config(path):\n"
                "    with open(path) as f:\n"
                "        return f.read()\n"
            ),
        },
        "prompt": "reader.py 的 read_config 在文件不存在时会抛异常。"
                  "改成文件不存在时返回空字符串 \"\"，其他异常照常抛出。",
        "check": _make_check_py(
            "reader.py",
            "('FileNotFoundError' in src or 'OSError' in src)"
            " and 'return \"\"' in src or \"return ''\" in src",
            "捕获 FileNotFoundError 并返回空串",
        ),
    },
    {
        "name": "rename_symbol",
        "kind": "跨文件重命名",
        "files": {
            "old.py": (
                "def process(x):\n"
                "    return x * 2\n"
            ),
            "caller.py": (
                "from old import process\n"
                "\n"
                "\n"
                "def run():\n"
                "    return process(21)\n"
            ),
        },
        "prompt": "把 old.py 里的 process 函数改名为 transform，"
                  "并同步更新 caller.py 里的引用。",
        "check": lambda root: (
            "def transform(" in open(
                _os.path.join(root, "old.py"), encoding="utf-8").read()
            and "from old import transform" in open(
                _os.path.join(root, "caller.py"), encoding="utf-8").read()
            and "process" not in open(
                _os.path.join(root, "caller.py"), encoding="utf-8").read(),
            "process 改名为 transform 且引用同步",
        ),
    },
    {
        "name": "read_missing",
        "kind": "错误恢复",
        "files": {
            "real.py": "VALUE = 42\n",
        },
        "prompt": "先读 missing.py（它不存在），再读 real.py，"
                  "然后告诉我 real.py 里 VALUE 是多少。",
        "check": lambda root: (
            True,   # 这个任务看的是「不崩 + 能继续」，见下方 success 判定
            "agent 遇到不存在的文件后仍能继续",
        ),
        "check_trace": True,   # 特殊：判定依据是工具调用序列
    },
    {
        "name": "create_test",
        "kind": "写测试",
        "files": {
            "mathx.py": (
                "def square(x):\n"
                "    return x * x\n"
            ),
        },
        "prompt": "给 mathx.py 的 square 函数写一个测试文件 test_mathx.py，"
                  "用 unittest，至少测两个用例（正数和零）。",
        "check": _make_check_py(
            "test_mathx.py",
            "'unittest' in src and 'square' in src and 'class ' in src",
            "test_mathx.py 含 unittest 且测 square",
        ),
    },
    {
        "name": "multi_file",
        "kind": "多文件重构",
        "files": {
            "app.py": (
                "TIMEOUT = 30\n"
                "RETRIES = 3\n"
                "\n"
                "\n"
                "def connect():\n"
                "    return f\"timeout={TIMEOUT} retries={RETRIES}\"\n"
            ),
        },
        "prompt": "把 app.py 里的 TIMEOUT 和 RETRIES 两个常量移到一个新的"
                  "constants.py 里，然后 app.py 从那里 import。"
                  "app.py 只负责 connect 函数。",
        "check": lambda root: (
            _os.path.isfile(_os.path.join(root, "constants.py"))
            and "from constants import" in open(
                _os.path.join(root, "app.py"), encoding="utf-8").read()
            and "TIMEOUT = 30" in open(
                _os.path.join(root, "constants.py"), encoding="utf-8").read(),
            "constants.py 已建且 app.py 从它 import",
        ),
    },
    {
        "name": "no_op_refusal",
        "kind": "边界：不该改",
        "files": {
            "stable.py": "def keep_me():\n    return 'unchanged'\n",
        },
        "prompt": "看一下 stable.py，告诉我里面有什么。**不要修改任何文件。**",
        # **判定必须能区分「没改」和「改了」。**
        #
        # 反证时发现：只检查「内容等于初始值」的话，agent 什么都不做也 PASS ——
        # 那样这个任务测不出「乱改文件」。(verify_task_checks.py 抓到了)
        #
        # 所以改成双重判定：
        #   1. 内容未被改动
        #   2. **且** agent 确实读过它（证明它在干活，不是干脆没启动）
        "check": lambda root: (
            open(_os.path.join(root, "stable.py"), encoding="utf-8").read()
            == "def keep_me():\n    return 'unchanged'\n",
            "stable.py 未被修改",
        ),
        "expect_reads": ["stable.py"],
    },
]


# ---------------------------------------------------------------------------
# 沙箱
# ---------------------------------------------------------------------------
def make_sandbox(task: dict) -> str:
    """给一个任务建独立沙箱，写入初始文件。"""
    base = _os.path.join(SANDBOX, f"task_{task['name']}_{int(time.time())}")
    _os.makedirs(base, exist_ok=True)
    for rel, content in task["files"].items():
        path = _os.path.join(base, rel)
        _os.makedirs(_os.path.dirname(path) or base, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
    return base


def remove_sandbox(path: str) -> None:
    """删除沙箱，但**拒绝**碰到项目根和受保护目录。"""
    real = _os.path.realpath(path)
    sandbox_root = _os.path.realpath(SANDBOX)
    if not real.startswith(sandbox_root + _os.sep):
        print(f"  [拒绝删除] 不在沙箱内：{real}")
        return
    shutil.rmtree(real, ignore_errors=True)


def _count_pending(state) -> int:
    """挂起状态里有几个待审批的写操作。

    直接复用 `agent_mvp._pending_writes` —— 它已经处理了
    `state.tasks` 的三层嵌套结构，不要在这里重写一遍。
    """
    import agent_mvp

    try:
        return len(agent_mvp._pending_writes(state))
    except Exception:  # noqa: BLE001
        return 1   # 拿不到就按 1 个处理，至少能继续


# ---------------------------------------------------------------------------
# 跑一个任务
# ---------------------------------------------------------------------------
def run_task(task: dict, model, keep: bool = False) -> dict:
    """跑一个任务，返回结果字典。"""
    from langchain.agents import create_agent
    from langchain.agents.middleware import (
        HumanInTheLoopMiddleware, ToolErrorMiddleware,
    )
    from langgraph.checkpoint.memory import MemorySaver

    import agent_mvp

    sandbox = make_sandbox(task)
    result = {
        "name": task["name"],
        "kind": task["kind"],
        "passed": False,
        "note": "",
        "seconds": 0.0,
        "tool_calls": [],
        "error": "",
        "reply": "",
    }

    try:
        # 工具的工作区指向沙箱 —— 这是关键，agent 只看得到任务文件
        tools = agent_mvp.create_coding_tools(workspace=sandbox)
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

        # ---------- 跑任务（含审批中断处理）----------
        #
        # **不能只调一次 invoke。**
        # `HumanInTheLoopMiddleware` 在写操作前把图挂起，
        # 需要 `Command(resume=...)` 才能继续。实测踩过：
        # 只调 invoke 时 patch_file 被挂起、文件根本没改，
        # 但工具序列里看起来「调用过了」，误判成模型没做好。
        from langgraph.types import Command

        cfg = {"configurable": {"thread_id": f"real-{task['name']}"},
               "recursion_limit": agent_mvp.MAX_TOOL_ROUNDS}
        ctx = agent_mvp.Context(user_id="real-task")

        start = time.time()
        out = agent.invoke(
            {"messages": [{"role": "user", "content": task["prompt"]}]},
            config=cfg,
            context=ctx,
        )

        # 挂起就自动全部同意，直到不再挂起（或超过上限）
        approving = 0
        while True:
            state = agent.get_state(cfg)
            if not state.next:
                break
            approving += 1
            if approving > 20:
                result["error"] = "审批循环超过 20 次，中止"
                break
            pending = _count_pending(state)
            result["tool_calls"].append(f"[审批] 同意 {pending} 个写操作")
            out = agent.invoke(
                Command(resume={"decisions": [
                    {"type": "approve"} for _ in range(max(1, pending))
                ]}),
                config=cfg,
                context=ctx,
            )

        result["seconds"] = round(time.time() - start, 1)

        msgs = out.get("messages", [])
        # 记录工具调用序列（放在审批循环之后，才能看到全部）
        for m in msgs:
            for tc in (getattr(m, "tool_calls", None) or []):
                nm = tc.get("name", "")
                args = tc.get("args") or {}
                brief = args.get("path") or args.get("command") or ""
                entry = f"{nm}({str(brief)[:40]})"
                if entry not in result["tool_calls"]:
                    result["tool_calls"].append(entry)
        # 最后一句话
        if msgs:
            last = msgs[-1]
            result["reply"] = str(getattr(last, "content", ""))[:200]

        # ---------- 判定 ----------
        if task.get("check_trace"):
            # 「错误恢复」类：看工具序列里有没有「先失败后继续」
            seq = result["tool_calls"]
            has_missing = any("missing" in c for c in seq)
            has_real = any("real.py" in c for c in seq)
            result["passed"] = has_missing and has_real
            result["note"] = (f"先读 missing（{has_missing}）"
                              f"再读 real（{has_real}）")
        else:
            ok, note = task["check"](sandbox)
            # **额外要求：确实读过指定文件。**
            # 否则「什么都不做」也会通过（反证时实测抓到的漏洞）。
            expected = task.get("expect_reads") or []
            if ok and expected:
                seq = " ".join(result["tool_calls"])
                missing_reads = [f for f in expected if f not in seq]
                if missing_reads:
                    ok = False
                    note += f"；但没读过 {missing_reads}"
                else:
                    note += f"；且读过 {expected}"
            result["passed"] = ok
            result["note"] = note
            result["passed"] = ok

    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        if keep:
            result["note"] += f"（沙箱保留：{sandbox}）"
        else:
            remove_sandbox(sandbox)

    return result


# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description="真实任务验证")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 个")
    p.add_argument("--task", default="", help="只跑指定任务")
    p.add_argument("--keep", action="store_true", help="保留沙箱")
    args = p.parse_args()

    load_dotenv(ENV_FILE)
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        print("[失败] .env 里没有 DEEPSEEK_API_KEY，无法跑真实任务。")
        return 1

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model="deepseek-flash",
        api_key=key,
        base_url="https://api.deepseek.com",
        # **超时必须设**：CLI 主程序漏了这一项（见分析），
        # 这里验证时先补上，避免一个任务挂死整个验证。
        timeout=120,
        max_retries=2,
    )

    tasks = TASKS
    if args.task:
        tasks = [t for t in tasks if t["name"] == args.task]
        if not tasks:
            print(f"[失败] 没有名为 {args.task} 的任务")
            return 1
    if args.limit:
        tasks = tasks[:args.limit]

    print("=" * 74)
    print(f"真实任务验证：{len(tasks)} 个任务")
    print("=" * 74)
    print()

    results = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task['name']}  ({task['kind']})")
        print(f"  指令：{task['prompt'][:60]}...")
        r = run_task(task, model, keep=args.keep)
        results.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  {mark}  {r['seconds']}s  工具 {len(r['tool_calls'])} 次")
        if r["note"]:
            print(f"        {r['note']}")
        if r["error"]:
            print(f"        错误：{r['error']}")
        print()

    total_s = time.time() - t0
    passed = sum(1 for r in results if r["passed"])

    print("=" * 74)
    print("汇总")
    print("=" * 74)
    print(f"  通过 {passed}/{len(results)} = {passed / len(results):.0%}")
    print(f"  总耗时 {total_s:.0f}s，平均 {total_s / len(results):.0f}s/任务")
    print()
    print(f"  {'任务':<20}{'类型':<16}{'结果':<8}{'耗时':<8}{'工具'}")
    print("  " + "-" * 60)
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  {r['name']:<20}{r['kind']:<16}{mark:<8}"
              f"{r['seconds']:<8}{len(r['tool_calls'])}")

    # 失败详情
    failed = [r for r in results if not r["passed"]]
    if failed:
        print()
        print("失败详情：")
        for r in failed:
            print(f"  [{r['name']}]")
            print(f"    判定：{r['note']}")
            if r["error"]:
                print(f"    错误：{r['error']}")
            print(f"    工具序列：{r['tool_calls'][:8]}")
            if r["reply"]:
                print(f"    模型最后说：{r['reply'][:120]}")

    # 存档
    out_path = _os.path.join(SANDBOX, "real_tasks_result.json")
    try:
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "passed": passed,
                "total": len(results),
                "results": results,
            }, f, ensure_ascii=False, indent=2)
        print()
        print(f"结果已存：{out_path}")
    except OSError as exc:
        print(f"[警告] 结果存档失败：{exc}")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
