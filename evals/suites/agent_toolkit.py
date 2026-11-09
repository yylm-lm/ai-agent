"""评估套件：eval_agent_toolkit。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os
import tempfile
import shutil
import subprocess

from support.results import Results

def eval_agent_toolkit(r: Results) -> None:
    """本轮新增的三项能力：glob / git / 批量确认（见 ARCHITECTURE.md 18）。

    每项都对应一个真实的编码痛点：
      glob   —— 按文件名找（search_files 只能按内容搜）
      git    —— 改错了能回退
      批量确认 —— 改 5 个文件不用按 5 次回车
    """
    print("\n[15/24] 工具补齐")

    import tempfile

    from tools_fs import FileTools, PathError
    from tools_git import GitTools

    # ---------- ① glob ----------
    fs = FileTools()
    out = fs.glob_files("*.py")
    ok_glob = ".py" in out and "个文件" in out
    if not ok_glob:
        r.fail(f"glob_files 未找到 py 文件：{out[:60]}")
    r.suite("glob 按文件名查找", ok_glob, out.splitlines()[0][:40])

    # 递归模式：**必须用多层目录测**，不能用 evals/ 这种扁平目录。
    # 实测踩过：`*.py` 和 `**/*.py` 在扁平目录里结果相同
    # （无 ** 时按 basename 匹配），所以破坏 ** 逻辑也测不出来。
    deep = tempfile.mkdtemp(dir=fs.workspace)
    try:
        os.makedirs(os.path.join(deep, "a", "b"), exist_ok=True)
        for rel in ("top.py", "a/mid.py", "a/b/deep.py"):
            with open(os.path.join(deep, rel), "w", encoding="utf-8") as f:
                f.write("# x\n")
        rel_deep = os.path.relpath(deep, fs.workspace)

        out_rec = fs.glob_files("**/*.py", path=rel_deep)
        ok_rec = all(x in out_rec for x in ("top.py", "mid.py", "deep.py"))
        if not ok_rec:
            r.fail(f"glob ** 递归没找到全部：{out_rec[:120]}")
        r.suite("glob 支持 ** 递归", ok_rec, "3 层目录")
    finally:
        import shutil as _sh

        _sh.rmtree(deep, ignore_errors=True)

    # 不匹配时给建议（而不是干巴巴的空）
    out_none = fs.glob_files("*.nonexistent_ext")
    ok_hint = "无匹配" in out_none and "**/" in out_none
    if not ok_hint:
        r.fail(f"glob 无匹配时缺少提示：{out_none[:60]}")
    r.suite("glob 无匹配给建议", ok_hint)

    # 受保护路径不出现
    ok_clean = "venv/" not in out and ".models" not in out
    if not ok_clean:
        r.fail("glob 结果里混入了受保护目录")
    r.suite("glob 跳过受保护目录", ok_clean)

    # 越界被拒
    try:
        fs.glob_files("*.py", path="../../")
        r.fail("glob 未拒绝越界路径")
        ok_bound = False
    except PathError:
        ok_bound = True
    r.suite("glob 拒绝越界", ok_bound)

    # ---------- ② git ----------
    # 在临时仓库里测，不碰真实项目
    tmp = tempfile.mkdtemp()
    try:
        import subprocess

        subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
        subprocess.run(["git", "config", "user.email", "e@e"],
                       cwd=tmp, check=True)
        subprocess.run(["git", "config", "user.name", "e"],
                       cwd=tmp, check=True)

        g = GitTools(workspace=tmp)
        ok_status = "git status" in g.git_status()
        if not ok_status:
            r.fail("git_status 无输出")
        r.suite("git_status 可用", ok_status)

        # 新文件应出现在 diff 里（git diff 本身不显示未跟踪文件）
        f1 = os.path.join(tmp, "x.txt")
        with open(f1, "w", encoding="utf-8") as f:
            f.write("hello\n")
        d = g.git_diff()
        ok_diff = "hello" in d or "x.txt" in d
        if not ok_diff:
            r.fail(f"git_diff 看不到新文件：{d[:80]}")
        r.suite("git_diff 含未跟踪文件", ok_diff)

        # 提交
        c = g.git_commit("测试提交")
        ok_commit = "已提交" in c
        if not ok_commit:
            r.fail(f"git_commit 失败：{c[:80]}")
        r.suite("git_commit 可用", ok_commit)

        # 无改动时不重复提交
        #
        # 注意要捕获异常：若实现坏掉，`git_commit` 可能抛 GitError
        # （而不是返回「没有改动」）。实测踩过——破坏后测试直接崩，
        # 输出被 traceback 打断，反而看不出是哪条断言失败。
        ok_idle = False
        try:
            c2 = g.git_commit("再提交")
            ok_idle = "没有改动" in c2
            if not ok_idle:
                r.fail(f"无改动仍提交了：{c2[:80]}")
        except Exception as exc:  # noqa: BLE001
            r.fail(f"无改动时 git_commit 抛异常：{type(exc).__name__}")
        r.suite("无改动不提交", ok_idle)

        # restore 回退
        with open(f1, "w", encoding="utf-8") as f:
            f.write("changed\n")
        g.git_restore("x.txt")
        with open(f1, encoding="utf-8") as f:
            ok_restore = f.read() == "hello\n"
        if not ok_restore:
            r.fail("git_restore 未还原内容")
        r.suite("git_restore 可回退", ok_restore)

        # 越界被拒
        try:
            g.git_diff("../../etc/passwd")
            r.fail("git_diff 未拒绝越界路径")
            ok_gbound = False
        except Exception:
            ok_gbound = True
        r.suite("git 拒绝越界", ok_gbound)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)

    # ---------- ③ 批量确认 ----------
    import agent_mvp

    st = agent_mvp.ApprovalState()
    ok_state = (st.mode == "ask" and not st.auto_approve
                and not st.auto_reject)
    if not ok_state:
        r.fail(f"ApprovalState 初始状态不对：{st.mode}")
    r.suite("确认状态初始为 ask", ok_state)

    st.mode = "all"
    ok_all = st.auto_approve and not st.auto_reject
    st.reset()
    ok_reset = st.mode == "ask"
    if not (ok_all and ok_reset):
        r.fail("ApprovalState 模式切换异常")
    r.suite("确认状态可切换/重置", ok_all and ok_reset)

    # git_commit 必须纳入确认（它改变仓库状态）
    ok_confirm_git = agent_mvp.CONFIRM_TOOLS.get("git_commit") is True
    if not ok_confirm_git:
        r.fail("git_commit 未纳入确认")
    r.suite("git_commit 需确认", ok_confirm_git)



