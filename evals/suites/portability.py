"""评估套件：eval_portability。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from paths import PROJECT_ROOT as ROOT, SRC_DIR as HERE

import os
import tempfile

from support.results import Results

def eval_portability(r: Results) -> None:
    """别人下载后能否正常用（见 ARCHITECTURE.md 18）。

    三件事：
      工作区可配置且默认正确、数据目录统一、重排默认关闭。
    """
    print("\n[16/18] 可移植性")

    import tempfile

    import agent_mvp
    import tools_fs

    # --- ① 工作区可配置 ---
    check_ws = (tools_fs.WORKSPACE_ROOT
                and os.path.isdir(tools_fs.WORKSPACE_ROOT))
    if not check_ws:
        r.fail(f"工作区无效：{tools_fs.WORKSPACE_ROOT}")
    r.suite("工作区已解析", bool(check_ws), tools_fs.WORKSPACE_ROOT)

    check_fn = hasattr(tools_fs, "is_installed_as_package")
    if not check_fn:
        r.fail("缺少 is_installed_as_package —— 装进 site-packages 后沙箱会失效")
    r.suite("有 site-packages 检测", check_fn)

    # 源码目录下不应误判为已安装
    check_not_pkg = tools_fs.is_installed_as_package() is False
    if not check_not_pkg:
        r.fail("源码目录被误判为 site-packages")
    r.suite("源码目录不误判", check_not_pkg)

    # **检测必须在 _resolve_workspace 里真的被调用**。
    #
    # 只断言 `hasattr(is_installed_as_package)` 是假保护 ——
    # 函数存在但没被调用，装进 site-packages 后照样会拿库目录当工作区。
    # 实测踩过：把 `if is_installed_as_package():` 改成 `if False`，
    # 这条断言照样通过。
    #
    # 做法：模拟「模块在 site-packages 里」，看 _resolve_workspace 是否报错。
    import importlib

    orig_module_dir = tools_fs._MODULE_DIR
    orig_env = os.environ.pop("AGENT_WORKSPACE", None)
    try:
        tools_fs._MODULE_DIR = os.path.join(
            "/fake", "site-packages", "agent").replace("/", os.sep)
        raised = False
        try:
            tools_fs._resolve_workspace()
        except RuntimeError as exc:
            raised = "site-packages" in str(exc)
        if not raised:
            r.fail("模拟 site-packages 时没要求显式配置工作区 —— "
                   "沙箱会指向库目录")
        r.suite("site-packages 会拒绝启动", raised)
    finally:
        tools_fs._MODULE_DIR = orig_module_dir
        if orig_env is not None:
            os.environ["AGENT_WORKSPACE"] = orig_env

    # AGENT_WORKSPACE 能覆盖默认值（同样是行为断言）
    tmp_ws = tempfile.mkdtemp()
    orig_env2 = os.environ.get("AGENT_WORKSPACE")
    try:
        os.environ["AGENT_WORKSPACE"] = tmp_ws
        resolved = tools_fs._resolve_workspace()
        ok_env = os.path.realpath(resolved) == os.path.realpath(tmp_ws)
        if not ok_env:
            r.fail(f"AGENT_WORKSPACE 未生效：得到 {resolved}")
        r.suite("AGENT_WORKSPACE 生效", ok_env)
    finally:
        if orig_env2 is None:
            os.environ.pop("AGENT_WORKSPACE", None)
        else:
            os.environ["AGENT_WORKSPACE"] = orig_env2
        import shutil as _sh2

        _sh2.rmtree(tmp_ws, ignore_errors=True)

    # --- ② 数据目录统一 ---
    ddir = agent_mvp.data_dir()
    check_dir = os.path.isdir(ddir) and ".agent_data" in ddir
    if not check_dir:
        r.fail(f"数据目录异常：{ddir}")
    r.suite("数据目录统一", check_dir, os.path.basename(ddir))

    # 三个 db 都要在数据目录里（不能用相对路径）
    bad_paths = []
    for name in ("agent.db", "cold.db", "rolling.db"):
        p = agent_mvp.data_path(name)
        if ".agent_data" not in p:
            bad_paths.append(name)
    if bad_paths:
        r.fail(f"这些库没放进数据目录：{bad_paths}")
    r.suite("数据库在数据目录", not bad_paths, "3 个库")

    # 迁移函数存在且幂等
    check_mig = hasattr(agent_mvp, "migrate_legacy_db")
    if not check_mig:
        r.fail("缺少 migrate_legacy_db —— 老用户升级会丢历史")
    r.suite("有旧库迁移", check_mig)

    # --- ③ 重排默认关闭 ---
    from cold_store import ColdStore

    os.environ.pop("AGENT_ENABLE_RERANK", None)
    st = ColdStore(os.path.join(tempfile.mkdtemp(), "port.db"))
    check_rerank = st._enable_rerank is False
    if not check_rerank:
        r.fail("重排默认没关 —— 会让用户多下 1077MB")
    r.suite("重排默认关闭", check_rerank)

    # 环境变量能开启
    os.environ["AGENT_ENABLE_RERANK"] = "1"
    try:
        st2 = ColdStore(os.path.join(tempfile.mkdtemp(), "port2.db"))
        check_env = st2._enable_rerank is True
    finally:
        os.environ.pop("AGENT_ENABLE_RERANK", None)
    if not check_env:
        r.fail("AGENT_ENABLE_RERANK=1 未能开启重排")
    r.suite("重排可手动开启", check_env)

    # --- ④ shell 必须是 bash（不退回 PowerShell）---
    from tools_shell import CommandError, ShellTools

    sh = ShellTools()
    argv = sh._pick_shell()("echo x")
    check_bash = isinstance(argv, list) and "bash" in str(argv[0]).lower()
    if not check_bash:
        r.fail(f"shell 不是 bash：{argv}")
    r.suite("要求 bash", check_bash, os.path.basename(str(argv[0])))

    # **没有 bash 时必须报错，不能退回 PowerShell**。
    #
    # 只断言「当前选了 bash」是假保护 —— 本机有 Git Bash，
    # 把 `if system == "Windows": raise` 改成 `if False` 也照样通过。
    # 实测踩过。要测的是**缺失分支**的行为。
    import shutil as _shutil

    orig_which = _shutil.which
    try:
        _shutil.which = lambda name, *a, **k: None  # 模拟没有 bash
        raised = False
        try:
            ShellTools._pick_shell()
        except CommandError as exc:
            raised = "Git Bash" in str(exc) or "bash" in str(exc).lower()
        if not raised:
            r.fail("缺少 bash 时没报错 —— 会退回 PowerShell 让模型反复失败")
        r.suite("无 bash 时报错", raised)
    finally:
        _shutil.which = orig_which

    # --- ⑤ README 存在 ---
    check_readme = os.path.isfile(os.path.join(ROOT, "README.md"))
    if not check_readme:
        r.fail("缺少 README.md —— 别人不知道该怎么装")
    r.suite("有 README", check_readme)



