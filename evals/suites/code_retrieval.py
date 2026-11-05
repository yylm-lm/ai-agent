"""评估套件：eval_code_retrieval。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os

from support.results import Results
from data.cases_code import CODE_RETRIEVAL_CASES, CODE_TOP1_MIN, CODE_TOP3_MIN

def eval_code_retrieval(r: Results) -> None:
    """代码库语义检索（见 ARCHITECTURE.md 20）。

    为什么单独一套：这是与对话检索**完全独立**的能力，
    用独立的表和独立的检索入口。它的质量不该由对话检索的套件保证。

    判定方式：**文件必须对 + 关键词必须出现**。
    不用精确函数名 —— 同一件事常有多个正确实现
    （回退既有 git_restore 也有 cmd_rollback），
    用函数名判定等于测「我有没有猜中某一个实现」。
    """
    print("\n[17/19] 代码检索")

    import tempfile

    from data.cases_code import (
        CODE_RETRIEVAL_CASES, CODE_TOP1_MIN, CODE_TOP3_MIN,
    )
    from code_chunking import split_code
    from code_index import CodeIndex
    from cold_store import ColdStore

    # ---------- ① 分块正确性（不依赖模型，快）----------
    sample = (
        '"""模块。"""\n'
        "\n"
        "import os\n"
        "\n"
        "\n"
        "def alpha(a, b):\n"
        "    return a + b\n"
        "\n"
        "\n"
        "class Gamma:\n"
        "    def delta(self):\n"
        "        return 1\n"
    )
    units = split_code(sample)
    names = [u.name for u in units]
    ok_split = ("alpha" in names and "Gamma" in names
                and "Gamma.delta" in names)
    if not ok_split:
        r.fail(f"AST 分块缺单元：{names}")
    r.suite("AST 按函数/类切分", ok_split, f"{len(units)} 个单元")

    # 行号必须精确（写字面量，不靠被测代码算）
    by_name = {u.name: u for u in units}
    ok_lines = (
        by_name.get("alpha") is not None
        and by_name["alpha"].start_line == 6
        and by_name["alpha"].end_line == 7
    )
    if not ok_lines:
        got = (by_name.get("alpha").start_line if "alpha" in by_name else "?")
        r.fail(f"alpha 行号不是 6-7，实际 {got}")
    r.suite("行号精确", ok_lines)

    # 语法错误不崩
    try:
        bad = split_code("def broken(:\n    pass\n")
        ok_bad = bad == []
    except Exception as exc:  # noqa: BLE001
        ok_bad = False
        r.fail(f"语法错误抛异常：{type(exc).__name__}")
    r.suite("语法错误返回空", ok_bad)

    # ---------- ② 索引与检索（要加载模型，慢）----------
    #
    # **项目根从 paths 取，不要自己数层级。**
    # 本文件在 `evals/suites/`，`dirname(dirname(__file__))` 得到的是
    # `evals/` 而不是项目根 —— 于是索引把整个 evals/ 也建了进去，
    # 评估代码和真实实现抢排名，top1 从 85% 掉到 10%（实测）。
    # 这正是 paths.py 警告过的那个坑。
    from paths import PROJECT_ROOT as root

    cold = ColdStore(":memory:")
    if not cold.semantic_available:
        # 模型不可用时跳过检索质量，但明确说明（不算通过）
        r.fail("embedding 模型不可用，代码检索无法验证")
        r.suite("代码检索可用", False, "模型缺失")
        return

    ci = CodeIndex(":memory:", cold_store=cold)
    try:
        stats = ci.index_code(root, incremental=False)
        ok_index = stats["files"] > 5 and stats["units"] > 50
        if not ok_index:
            r.fail(f"索引规模异常：{stats}")
        r.suite("索引真实项目", ok_index,
                f"{stats['files']} 文件 / {stats['units']} 单元")

        # 增量：第二次应显著更少
        again = ci.index_code(root, incremental=True)
        ok_incr = again["files"] < stats["files"]
        if not ok_incr:
            r.fail(f"增量索引没生效：第一次 {stats['files']}，"
                   f"第二次 {again['files']}")
        r.suite("增量索引生效", ok_incr, f"第二次 {again['files']} 个")

        # 跳过的目录
        with ci.conn:
            paths = [r0[0] for r0 in ci.conn.execute(
                "SELECT DISTINCT path FROM code_units")]
        bad_dirs = [p for p in paths
                    if p.startswith(("venv/", ".models/", ".git/",
                                     "evals/", "__pycache__/"))]
        if bad_dirs:
            r.fail(f"索引里混入了应跳过的目录：{bad_dirs[:3]}")
        r.suite("跳过 venv/.git/测试目录", not bad_dirs, f"{len(paths)} 文件")

        # ---------- ③ 检索质量 ----------
        def _hit_ok(h: dict, want_path, keywords: set) -> bool:
            paths_ = (want_path if isinstance(want_path, tuple)
                      else (want_path,))
            if not any(h["path"].endswith(p) for p in paths_):
                return False
            blob = " ".join([
                h["name"], h.get("signature") or "",
                h.get("docstring") or "", h.get("text") or "",
            ])
            return any(k in blob for k in keywords)

        top1 = 0
        top3 = 0
        misses = []
        for query, want_path, kw, note in CODE_RETRIEVAL_CASES:
            hits = ci.retrieve_code(query, top_k=3)
            h1 = bool(hits) and _hit_ok(hits[0], want_path, kw)
            h3 = any(_hit_ok(h, want_path, kw) for h in hits)
            top1 += h1
            top3 += h3
            if not h3:
                misses.append(
                    f"{query!r} 期望 {want_path}，实际 "
                    f"{[(h['path'], h['name']) for h in hits][:2]}")

        n = len(CODE_RETRIEVAL_CASES)
        for m in misses:
            r.fail(m)
        r.suite("代码检索 top1", top1 / n >= CODE_TOP1_MIN,
                f"{top1}/{n} = {top1/n:.0%}，线 {CODE_TOP1_MIN:.0%}")
        r.suite("代码检索 top3", top3 / n >= CODE_TOP3_MIN,
                f"{top3}/{n} = {top3/n:.0%}，线 {CODE_TOP3_MIN:.0%}")

        # ---------- ④ module 降权必须真的生效 ----------
        #
        # 为什么单独测：上面的 top1/top3 用「文件对 + 关键词对」判定，
        # 而 `<module>` 单元里也有模块文档字符串，常常同时满足两个条件 ——
        # 于是**去掉降权，指标可能不变**（实测确认过：去掉后仍是 17/20）。
        #
        # 但降权确实有用：它把 `<module>` 从第 1 名压下去，
        # 让用户看到的是能改的函数，而不是 import 列表。
        # 所以这里直接断言「module 不该抢到 top1」。
        module_top1 = 0
        for query, _wp, _kw, _note in CODE_RETRIEVAL_CASES:
            hits = ci.retrieve_code(query, top_k=1)
            if hits and hits[0]["kind"] == "module":
                module_top1 += 1
        ok_kind = module_top1 <= 2
        if not ok_kind:
            r.fail(f"{module_top1}/{n} 条查询的 top1 是 <module>，"
                   f"说明降权失效（用户要的是函数，不是 import 列表）")
        r.suite("module 不抢 top1", ok_kind, f"{module_top1}/{n}")

        # ---------- ⑤ 项目骨架（project_map）----------
        #
        # 与代码检索互补：检索是「知道要找什么」，骨架是「先看看有什么」。
        from repo_map import build_repo_map, estimate_tokens, repo_map_stats

        stats_map = repo_map_stats(root)
        ok_map_stats = stats_map["files"] > 5 and stats_map["symbols"] > 50
        if not ok_map_stats:
            r.fail(f"repo map 统计异常：{stats_map}")
        r.suite("repo map 能解析项目", ok_map_stats,
                f"{stats_map['files']} 文件 / {stats_map['symbols']} 符号")

        skeleton = build_repo_map(root, token_budget=4000)
        ok_map_content = ("ContextManager" in skeleton
                          or "ColdStore" in skeleton)
        if not ok_map_content:
            r.fail(f"骨架里没有核心类：{skeleton[:300]}")
        r.suite("骨架含核心类", ok_map_content)

        # 预算必须真的生效
        tiny = build_repo_map(root, token_budget=600)
        tiny_tok = estimate_tokens(tiny)
        ok_budget = tiny_tok <= 600 * 1.6
        if not ok_budget:
            r.fail(f"600 token 预算产出 {tiny_tok} token，超太多")
        r.suite("repo map 预算生效", ok_budget, f"{tiny_tok}/600")

        # 关注点标记
        focused = build_repo_map(root, focus="检索")
        ok_focus = "★" in focused
        if not ok_focus:
            r.fail("focus 参数没生效（没有 ★ 标记）")
        r.suite("repo map 支持关注点", ok_focus)
    finally:
        ci.close()
        cold.close()



