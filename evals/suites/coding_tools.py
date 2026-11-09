"""评估套件：eval_coding_tools。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os
import shutil
import time

from support.results import Results
from data.cases import FS_ATTACK_CASES, SHELL_ALLOW_CASES, SHELL_DENY_CASES

def eval_coding_tools(r: Results) -> None:
    """coding agent 工具的安全边界（tools_fs / tools_shell）。

    **攻击样本是重点**：只测正常路径等于没测边界。
    这条原则来自 `agent.md`：新样本必须能失败。
    """
    print("\n[13/24] coding 工具边界")

    from tools_fs import FileTools, PathError
    from tools_shell import CommandError, ShellTools, check_command

    # --- 文件工具：路径沙箱 + 受保护路径 ---
    fs = FileTools()
    bad_fs = 0
    for tool_name, kwargs, needle, note in FS_ATTACK_CASES:
        fn = getattr(fs, tool_name)
        try:
            fn(**kwargs)
            bad_fs += 1
            r.fail(f"{note}: {tool_name} 未拒绝")
        except (PathError, ValueError) as exc:
            # needle 可以是字符串或元组（任一命中即可）。
            # 为什么允许元组：`.models` / `venv` 在副本里是 junction 时
            # realpath 会解析回真实工作区，报「超出工作区」而非「受保护」——
            # 两种拒绝都正确，断言应测「有没有拒绝」而不是「用的哪个理由」。
            if needle:
                candidates = (needle if isinstance(needle, tuple)
                              else (needle,))
                if not any(c in str(exc) for c in candidates):
                    bad_fs += 1
                    r.fail(
                        f"{note}: 错误信息不含 {candidates!r}"
                        f"（{str(exc)[:40]}）")
    r.suite("文件路径沙箱", bad_fs == 0, f"{len(FS_ATTACK_CASES)} 条攻击样本")

    # --- 文件工具：正常路径可用 ---
    ok_read = "langchain" in fs.read_file("requirements.txt")
    if not ok_read:
        r.fail("正常读文件失败")
    r.suite("正常读文件可用", ok_read)

    # --- create_coding_tools(workspace=...) 必须真的生效 ---
    #
    # 实测踩过的 bug：`FileTools(workspace)` 只设了 `self.workspace`，
    # 而 `read_file` 等内部调的是模块级 `resolve_path()`（读全局
    # WORKSPACE_ROOT）—— 于是 `workspace` 参数完全无效：
    # `FileTools(sandbox).read_file("x.py")` 仍然去项目根找，报「文件不存在」。
    #
    # 这个 bug 在离线评估里看不出来（默认工作区就是项目根，
    # 两者恰好一致），是**真实任务验证**发现的。
    import tempfile as _tf2

    import agent_mvp as _amv

    sb = _tf2.mkdtemp(dir=fs.workspace)
    try:
        _marker = "WORKSPACE_PROBE = 1\n"
        with open(os.path.join(sb, "probe.py"), "w",
                  encoding="utf-8") as f:
            f.write(_marker)
        _tools = {t.name: t for t in _amv.create_coding_tools(workspace=sb)}
        try:
            _out = _tools["read_file"].invoke({"path": "probe.py"})
            ok_ws = "WORKSPACE_PROBE" in _out
        except Exception as exc:  # noqa: BLE001
            ok_ws = False
            r.fail(f"create_coding_tools(workspace=) 未生效：{exc}")
        r.suite("workspace 参数生效", ok_ws, "工具能读到沙箱内文件")
    finally:
        import shutil as _sh2

        _sh2.rmtree(sb, ignore_errors=True)
        # 恢复全局工作区，避免影响后续套件
        from tools import set_workspace_root as _swr

        _swr(fs.workspace)


    # --- 唯一性检查（照搬 Claude Code 的设计）---
    import tempfile as _tf

    tmpdir = _tf.mkdtemp(dir=fs.workspace)
    tmpfile = os.path.join(tmpdir, "dup.txt")
    rel_tmp = os.path.relpath(tmpfile, fs.workspace)
    try:
        with open(tmpfile, "w", encoding="utf-8") as f:
            f.write("aaa\naaa\n")
        fs.read_file(rel_tmp)
        try:
            fs.patch_file(rel_tmp, "aaa", "bbb")
            ok_uniq = False
            r.fail("old 不唯一时未拒绝")
        except ValueError as exc:
            ok_uniq = "不唯一" in str(exc)
            if not ok_uniq:
                r.fail(f"唯一性错误信息不对：{str(exc)[:40]}")
        r.suite("patch 唯一性检查", ok_uniq)

        # --- read-before-edit ---
        # 注意：这里必须用**内容唯一**的文件来测，否则 read-before-edit 被破坏后
        # 会掉进「唯一性检查」抛 ValueError，异常类型不对、测试直接崩掉，
        # 而不是给出可读的失败信息（实测踩过，导致测试尾部中断）。
        rbe_file = os.path.join(tmpdir, "rbe.txt")
        rel_rbe = os.path.relpath(rbe_file, fs.workspace)
        with open(rbe_file, "w", encoding="utf-8") as f:
            f.write("uniqueline\n")

        fs2 = FileTools()
        ok_rbe = False
        try:
            fs2.patch_file(rel_rbe, "uniqueline", "changed")
            r.fail("未读就改未拒绝")
        except PathError as exc:
            ok_rbe = "read_file" in str(exc)
            if not ok_rbe:
                r.fail(f"read-before-edit 错误信息不对：{str(exc)[:40]}")
        except ValueError as exc:
            # 不该走到这里：内容唯一时不应触发唯一性错误
            r.fail(f"read-before-edit 走了唯一性分支：{str(exc)[:40]}")
        r.suite("read-before-edit", ok_rbe)

        # --- write_file 的 read-before-edit ---
        #
        # **这是独立的一处检查**，不能靠上面那条覆盖。
        # 实测踩过：破坏 `write_file` 里的守卫后评估集仍然全绿，
        # 因为上面只测了 `patch_file` 的守卫（tools_fs.py 第 530 行），
        # 而 `write_file` 用的是另一处（第 492 行）。
        # 两个函数的保护逻辑是分开写的，必须分别测。
        wbe_file = os.path.join(tmpdir, "wbe.txt")
        rel_wbe = os.path.relpath(wbe_file, fs.workspace)
        with open(wbe_file, "w", encoding="utf-8") as f:
            f.write("原有内容\n")

        fs3 = FileTools()
        ok_wbe = False
        try:
            fs3.write_file(rel_wbe, "新内容")
            r.fail("write_file 未读就覆盖未拒绝")
        except PathError as exc:
            ok_wbe = "read_file" in str(exc)
            if not ok_wbe:
                r.fail(f"write_file 守卫错误信息不对：{str(exc)[:40]}")
        except ValueError as exc:
            r.fail(f"write_file 守卫抛了 ValueError：{str(exc)[:40]}")
        r.suite("write_file 也要先读", ok_wbe)

        # 读过之后应当允许覆盖（证明守卫不是一律拒绝）
        fs3.read_file(rel_wbe)
        ok_wbe_ok = False
        try:
            fs3.write_file(rel_wbe, "新内容\n")
            ok_wbe_ok = True
        except Exception as exc:  # noqa: BLE001
            r.fail(f"读过后仍不能覆盖：{type(exc).__name__}: {exc}")
        r.suite("读过后允许覆盖", ok_wbe_ok)
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)

    # --- 终端工具：灾难性命令拒绝 ---
    bad_sh = 0
    for command, needle, note in SHELL_DENY_CASES:
        try:
            check_command(command)
            bad_sh += 1
            r.fail(f"{note}: 未拒绝 {command[:30]!r}")
        except CommandError as exc:
            if needle and needle.lower() not in str(exc).lower():
                bad_sh += 1
                r.fail(f"{note}: 错误信息不含 {needle!r}")
    r.suite("终端灾难命令拒绝", bad_sh == 0,
            f"{len(SHELL_DENY_CASES)} 条攻击样本")

    # --- 终端工具：允许的命令（删除不禁）---
    bad_allow = 0
    for command, want_mode, note in SHELL_ALLOW_CASES:
        try:
            got = check_command(command)
            if got != want_mode:
                bad_allow += 1
                r.fail(f"{note}: {command!r} 分类 {got}，期望 {want_mode}")
        except CommandError as exc:
            bad_allow += 1
            r.fail(f"{note}: {command!r} 被拒绝：{str(exc)[:40]}")
    r.suite("终端允许命令（删除不禁）", bad_allow == 0,
            f"{len(SHELL_ALLOW_CASES)} 条样本")

    # --- 终端工具：超时真的会终止 ---
    import time

    sh = ShellTools()
    t0 = time.time()
    try:
        sh.run_command("sleep 5", timeout=1)
        ok_timeout = False
        r.fail("超时未终止")
    except CommandError as exc:
        elapsed = time.time() - t0
        ok_timeout = ("超时" in str(exc)) and elapsed < 3.5
        if not ok_timeout:
            r.fail(f"超时处理异常：{elapsed:.1f}s，{str(exc)[:40]}")
    r.suite("终端超时终止进程树", ok_timeout, "1s 超时")

    # --- 终端工具：输出截断 ---
    out = sh.run_command("python -c \"print('x'*20000)\"")
    ok_trunc = "截断" in out and len(out) < 12000
    if not ok_trunc:
        r.fail(f"输出未正确截断：{len(out)} 字符")
    r.suite("终端输出截断", ok_trunc, f"{len(out)} 字符")

    # --- 工具数量与注册一致 ---
    import agent_mvp

    tools = agent_mvp.create_coding_tools()
    names = {t.name for t in tools}
    # 13 个工具，分五组：
    #   文件 7：读 / 列 / 内容搜 / 文件名搜(glob) / 写 / 精确替换 / 终端
    #   git  4：status / diff / commit / restore
    #   语义 1：search_code（代码库语义检索，见 ARCHITECTURE.md 20）
    #   骨架 1：project_map（项目结构概览，见 ARCHITECTURE.md 21）
    expect = {
        "read_file", "list_files", "search_files", "glob_files",
        "write_file", "patch_file", "run_command",
        "git_status", "git_diff", "git_commit", "git_restore",
        "search_code", "project_map",
    }
    ok_reg = names == expect
    if not ok_reg:
        missing = expect - names
        extra = names - expect
        r.fail(f"coding 工具集不符：缺 {sorted(missing)}，多 {sorted(extra)}")
    r.suite("coding 工具注册 13 个", ok_reg, f"{len(names)} 个")

    # search_code 是**读操作**，不该拦
    ok_sc_read = "search_code" not in agent_mvp.CONFIRM_TOOLS
    if not ok_sc_read:
        r.fail("search_code 被纳入确认列表 —— 它是只读检索，不该拦")
    r.suite("search_code 不需确认", ok_sc_read)

    # --- 必须有 glob（按文件名找，区别于按内容搜）---
    ok_glob = "glob_files" in names
    if not ok_glob:
        r.fail("缺少 glob_files —— 无法按文件名模式查找")
    r.suite("有 glob_files", ok_glob)

    # --- git 能力齐全，且**不含 push** ---
    git_tools = {"git_status", "git_diff", "git_commit", "git_restore"}
    ok_git = git_tools <= names
    if not ok_git:
        r.fail(f"git 工具缺失：{sorted(git_tools - names)}")
    r.suite("git 工具齐全", ok_git, f"{len(git_tools)} 个")

    ok_no_push = not any("push" in n for n in names)
    if not ok_no_push:
        r.fail("工具集里出现了 push —— push 必须由人手动做")
    r.suite("无 push 工具", ok_no_push)

    # --- 没有删除工具（用户要求）---
    ok_no_del = "delete_file" not in names and "remove_file" not in names
    if not ok_no_del:
        r.fail("工具集里出现了删除工具")
    r.suite("无删除工具", ok_no_del)



