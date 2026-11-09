"""评估套件：eval_policy（模式与权限）。

守护的 bug（都是改造前真实存在的）：

1. **`run_command` 不在审批表里**。改前 `CONFIRM_TOOLS` 只有
   write_file / patch_file / git_commit，而 `run_command` 是权限
   最大的工具（`rm`、`git reset --hard`、`pip install` 都走它）。
   于是「只读」只是一个说法，没有任何实现手段。
2. **没有模式概念**，不存在「先看方案再动手」。
3. **门禁只在 middleware 里**：CLI 和评估集直接调
   `create_coding_tools()` 会完全绕过 —— 也就是「实现完就以为
   生效了」那类问题（AGENTS.md 的坑）。本套件因此**从工具层
   直接调 `.func()`**，而不是走 HTTP，确保门禁真的在工具里。

期望值全部写字面量，不引用 policy 里的常量（规则 3）。
"""

from __future__ import annotations

from support.results import Results


def eval_policy(r: Results) -> None:
    """模式与权限：拒绝该拒绝的、放行该放行的。"""
    print("\n[20/24] 模式与权限")

    import policy

    # --- 归一化：非法输入不能炸 ---
    bad_inputs = [
        ("", ""),
        (None, None),
        ("nonsense", "god"),
        ("PLAN", "FULL"),
    ]
    bad = 0
    for mode, perm in bad_inputs:
        try:
            m, p = policy.normalize(mode, perm)
            if m not in ("plan", "execute"):
                bad += 1
                r.fail(f"normalize({mode!r}) 得到非法 mode {m!r}")
            if p not in ("readonly", "workspace", "full"):
                bad += 1
                r.fail(f"normalize({perm!r}) 得到非法 permission {p!r}")
        except Exception as exc:  # noqa: BLE001
            bad += 1
            r.fail(f"normalize({mode!r},{perm!r}) 抛异常：{exc}")
    r.suite("模式/权限归一化不炸", bad == 0)

    # --- 写工具在 plan / readonly 下必须被拒 ---
    # 注意：这里断言的是「工具层拒绝」，不是 HTTP 层。
    import agent_mvp

    def try_call(tools, name, **kwargs) -> tuple[bool, str]:
        by = {t.name: t for t in tools}
        if name not in by:
            return False, f"工具缺失：{name}"
        try:
            out = by[name].func(**kwargs)
            return True, str(out)[:120]
        except ValueError as exc:
            return False, str(exc)

    plan_tools = agent_mvp.create_coding_tools(
        mode="plan", permission="workspace")
    denied_cases = [
        ("write_file", {"path": "x.py", "content": "hi"}),
        ("patch_file", {"path": "x.py", "old": "a", "new": "b"}),
        ("run_command", {"command": "rm -rf build"}),
    ]
    bad = 0
    for name, kwargs in denied_cases:
        ran, detail = try_call(plan_tools, name, **kwargs)
        if ran:
            bad += 1
            r.fail(f"计划模式下 {name} 竟然执行了：{detail}")
        elif "策略拒绝" not in detail:
            bad += 1
            r.fail(f"计划模式下 {name} 的拒绝理由不像拒绝：{detail}")
    r.suite("计划模式拒绝写操作", bad == 0, f"{len(denied_cases)} 个工具")

    # --- 计划模式下只读命令仍可跑 ---
    # 如果连 ls 都禁，模型没法给出有依据的方案 —— 这是刻意的设计，
    # 用一条断言钉住，防止将来"顺手"把 plan 做成全禁。
    ran, detail = try_call(plan_tools, "run_command",
                           command="echo plan-readonly-ok")
    ok = ran and "plan-readonly-ok" in detail
    if not ok:
        r.fail(f"计划模式下只读命令被禁了：{detail}")
    r.suite("计划模式放行只读命令", ok)

    # --- 只读权限：写拒绝、读放行 ---
    ro_tools = agent_mvp.create_coding_tools(permission="readonly")
    ran_write, detail = try_call(ro_tools, "write_file",
                                 path="y.py", content="hi")
    bad = 0
    if ran_write:
        bad += 1
        r.fail(f"只读权限下 write_file 执行了：{detail}")
    elif "只读" not in detail:
        bad += 1
        r.fail(f"只读权限的拒绝理由没说是只读：{detail}")
    ran_read, detail2 = try_call(ro_tools, "list_files", path=".")
    if not ran_read:
        bad += 1
        r.fail(f"只读权限下 list_files 被拒：{detail2}")
    r.suite("只读权限：写拒绝读放行", bad == 0)

    # --- needs_approval 的 6 种组合（字面量期望） ---
    # 表：(mode, permission, 工具, 参数, 期望是否要确认)
    matrix = [
        ("plan", "workspace", "write_file", {}, False),
        ("plan", "full", "write_file", {}, False),
        ("execute", "readonly", "write_file", {}, False),
        ("execute", "workspace", "write_file", {}, True),
        ("execute", "full", "write_file", {}, False),
        ("execute", "workspace", "run_command", {"command": "rm -rf x"}, True),
        ("execute", "full", "run_command", {"command": "rm -rf x"}, True),
        ("execute", "full", "run_command", {"command": "ls"}, False),
        ("execute", "workspace", "run_command", {"command": "ls"}, False),
        ("execute", "full", "git_commit", {"message": "m"}, True),
        ("execute", "workspace", "read_file", {"path": "a"}, False),
    ]
    bad = 0
    for mode, perm, name, args, want in matrix:
        got = policy.needs_approval(mode, perm, name, args)
        if got != want:
            bad += 1
            r.fail(f"needs_approval({mode},{perm},{name},{args}) "
                   f"= {got}，期望 {want}")
    r.suite("要不要弹确认（11 条组合）", bad == 0, f"{len(matrix)} 条样本")

    # --- 关键回归：run_command 必须被纳入管辖 ---
    # 改造前 CONFIRM_TOOLS 只有 3 个键，run_command 不在其中。
    # 这条断言直接钉住「非只读命令会被拦」。
    old_confirm = {"write_file", "patch_file", "git_commit"}
    ran, detail = try_call(ro_tools, "run_command", command="rm -rf /tmp/x")
    ok = (not ran) and "策略拒绝" in detail
    if not ok:
        r.fail(f"只读权限下 rm 没有被拦：ran={ran} {detail}")
    r.suite("只读权限拦住 rm（run_command 已纳入管辖）", ok,
            f"旧审批表只有 {len(old_confirm)} 个工具")

    # --- 完全权限下写文件放行，但命令仍要问 ---
    full_tools = agent_mvp.create_coding_tools(permission="full")
    ok_full, reason = policy.check(
        "execute", "full", "write_file", {"path": "z.py"})
    bad = 0
    if not ok_full:
        bad += 1
        r.fail(f"完全权限下 write_file 被拒：{reason}")
    if policy.needs_approval("execute", "full", "write_file", {}):
        bad += 1
        r.fail("完全权限下 write_file 仍在要求确认（前端会显示错的提示）")
    if not policy.needs_approval("execute", "full", "run_command",
                                 {"command": "rm -rf x"}):
        bad += 1
        r.fail("完全权限下 rm 不再要求确认 —— 等于无限制")
    r.suite("完全权限只放行写文件，不放行命令", bad == 0)

    # --- 默认值必须保持改造前的行为 ---
    # 不传 mode/permission 时，工具应当**不加包装**，行为与从前一致。
    default_tools = agent_mvp.create_coding_tools()
    by = {t.name: t for t in default_tools}
    func_name = getattr(by["write_file"].func, "__name__", "")
    ok = not func_name.startswith("gated")
    if not ok:
        r.fail("默认参数下工具被额外包装了，会改变既有行为")
    r.suite("默认参数不改变既有行为", ok, f"func={func_name}")

    # --- 拒绝理由要能指导模型下一步 ---
    # 计划模式被拒后，模型应该知道"去输出方案"，而不是原地重试。
    _, reason = policy.check("plan", "workspace", "write_file", {})
    has_hint = ("计划模式" in reason) and ("方案" in reason)
    if not has_hint:
        r.fail(f"计划模式拒绝理由缺少可执行的下一步：{reason}")
    r.suite("拒绝理由含下一步指引", has_hint)
