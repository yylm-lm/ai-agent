"""Git 工具：查看状态、看 diff、提交。

为什么需要
----------
改了文件之后如果无法回退，改错就是灾难。主流 coding agent
（Claude Code / Cline / Aider）都会在改动后自动 commit，
出问题能 `git checkout` 回去。

本模块提供**最小**的 git 能力：

    git_status  看有哪些改动
    git_diff    看具体改了什么
    git_commit  提交（可自动生成 message）

**绝不提供 push**。push 是外向操作，出错影响别人，必须由人来做。

安全边界
--------
- 只允许在工作区内操作（沿用 tools_fs 的路径沙箱）
- 命令全部走 argv 列表，不拼 shell 字符串（避免注入）
- 不提供 reset --hard / clean -fd 这类破坏性操作
"""

from __future__ import annotations

import os
import subprocess

# git 命令超时（秒）
GIT_TIMEOUT = 30
# diff 输出上限（字符）
MAX_DIFF_CHARS = 6000
# 自动生成的 commit message 上限
MAX_MESSAGE_CHARS = 200


class GitError(Exception):
    """git 操作失败或不被允许。"""


def _run_git(args: list[str], cwd: str) -> tuple[int, str, str]:
    """执行 git 命令，返回 (退出码, stdout, stderr)。

    **用 argv 列表而不是 shell 字符串**：避免命令注入，
    也避免路径里的空格被拆开。
    """
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT,
        )
    except FileNotFoundError as exc:
        raise GitError("找不到 git 命令，请确认已安装并加入 PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git 命令超时（{GIT_TIMEOUT}s）") from exc
    return proc.returncode, proc.stdout or "", proc.stderr or ""


class GitTools:
    """一组最小的 git 工具。"""

    def __init__(self, workspace: str | None = None):
        # **默认工作区是项目根，不是模块目录**（理由同 shell.py）。
        from .shell import PROJECT_ROOT

        self.workspace = workspace or PROJECT_ROOT

    # ---------- 状态 ----------
    def git_status(self) -> str:
        """显示工作区改动摘要。"""
        code, out, err = _run_git(["status", "--short", "--branch"],
                                  self.workspace)
        if code != 0:
            raise GitError(f"git status 失败：{err.strip()[:200]}")
        if not out.strip():
            return "[git status] 无输出（可能不是 git 仓库）"
        return f"[git status]\n{out.rstrip()}"

    # ---------- 路径校验 ----------
    def _safe_rel(self, path: str) -> str:
        """把路径校验并转成相对 self.workspace 的形式。

        **不能直接用 tools_fs.resolve_path** —— 那个函数绑死在
        项目根目录上，而 GitTools 支持自定义 workspace（测试要用临时仓库）。
        实测踩过：在 C 盘临时仓库里调 resolve_path，
        它把路径解析到 D 盘的项目目录，`os.path.relpath` 直接报
        「path is on mount 'D:', start on mount 'C:'」。
        """
        raw = (path or "").strip()
        if not raw:
            raise GitError("路径不能为空")

        candidate = raw if os.path.isabs(raw) else os.path.join(
            self.workspace, raw)
        real = os.path.realpath(candidate)
        root = os.path.realpath(self.workspace)

        if real != root and not real.startswith(root + os.sep):
            raise GitError(
                f"路径超出工作区：{path!r} 解析为 {real}，"
                f"允许范围是 {root}"
            )
        return os.path.relpath(real, root).replace(os.sep, "/")

    # ---------- 差异 ----------
    def git_diff(self, path: str = "", staged: bool = False) -> str:
        """显示具体改动。

        path 为空则看全部；staged=True 看已暂存的改动。

        **包含未跟踪文件**：`git diff` 本身不显示新文件，
        但模型最常问的就是「我刚创建的文件长什么样」。
        所以额外把未跟踪文件的内容也列出来。
        """
        args = ["diff", "--stat", "--patch"]
        if staged:
            args.insert(1, "--cached")
        if path:
            rel = self._safe_rel(path)
            args += ["--", rel]

        code, out, err = _run_git(args, self.workspace)
        if code != 0:
            raise GitError(f"git diff 失败：{err.strip()[:200]}")

        sections: list[str] = []
        if out.strip():
            sections.append(out.rstrip())

        # 补充未跟踪文件（git diff 不显示它们）
        if not staged:
            _, untracked, _ = _run_git(
                ["ls-files", "--others", "--exclude-standard"],
                self.workspace)
            new_files = [ln.strip() for ln in untracked.splitlines()
                         if ln.strip()]
            if path:
                rel = self._safe_rel(path)
                new_files = [f for f in new_files if f == rel]
            if new_files:
                listing = "\n".join(f"  + {f}" for f in new_files[:30])
                more = (f"\n  …另有 {len(new_files) - 30} 个"
                        if len(new_files) > 30 else "")
                sections.append(
                    f"[未跟踪的新文件 {len(new_files)} 个]\n"
                    f"{listing}{more}")

        if not sections:
            return "[git diff] 没有改动"

        text = "\n\n".join(sections)
        if len(text) > MAX_DIFF_CHARS:
            text = (text[:MAX_DIFF_CHARS]
                    + f"\n[…diff 已截断，原长 {len(text):,} 字符]")
        return f"[git diff]\n{text}"

    # ---------- 提交 ----------
    def git_commit(self, message: str, paths: list[str] | None = None,
                   add_all: bool = True) -> str:
        """提交当前改动。

        Args:
            message: commit message。空则自动按改动文件生成。
            paths: 只提交这些路径；为空则提交全部（add_all）。
            add_all: 是否 `git add -A`。设 False 时只提交已暂存内容。

        返回：提交结果摘要。

        **不做的事**：不 push、不 amend、不 reset。
        """
        # 先确认有东西可提交
        code, out, err = _run_git(["status", "--porcelain"], self.workspace)
        if code != 0:
            raise GitError(f"git status 失败：{err.strip()[:200]}")
        if not out.strip():
            return "[git commit] 没有改动需要提交"

        changed_files = [ln[3:].strip() for ln in out.splitlines()
                         if ln.strip()]

        # 生成 message
        msg = (message or "").strip()
        if not msg:
            preview = "、".join(changed_files[:5])
            if len(changed_files) > 5:
                preview += f" 等 {len(changed_files)} 个文件"
            msg = f"Update {preview}"
        msg = msg[:MAX_MESSAGE_CHARS]

        # 暂存
        if paths:
            rels = [self._safe_rel(p) for p in paths]
            code, _, err = _run_git(["add", "--", *rels], self.workspace)
            if code != 0:
                raise GitError(f"git add 失败：{err.strip()[:200]}")
        elif add_all:
            code, _, err = _run_git(["add", "-A"], self.workspace)
            if code != 0:
                raise GitError(f"git add 失败：{err.strip()[:200]}")

        # 提交
        code, out, err = _run_git(["commit", "-m", msg], self.workspace)
        if code != 0:
            detail = (err or out).strip()[:300]
            raise GitError(f"git commit 失败：{detail}")

        # 取提交哈希
        _, sha, _ = _run_git(["rev-parse", "--short", "HEAD"],
                             self.workspace)
        sha = sha.strip() or "?"
        return (f"[已提交 {sha}] {msg}\n"
                f"改动 {len(changed_files)} 个文件："
                f"{'、'.join(changed_files[:8])}"
                f"{' …' if len(changed_files) > 8 else ''}\n"
                f"提示：需要回退时可用 git checkout / git reset（由你手动操作）")

    # ---------- 回退提示 ----------
    def git_restore(self, path: str) -> str:
        """把**未提交**的改动还原到上次提交的状态。

        只对已跟踪文件生效（`git checkout -- <path>`）。
        新建的未跟踪文件不会被删除 —— 那属于删除操作，本工具不提供。
        """
        rel = self._safe_rel(path)

        code, out, err = _run_git(["checkout", "--", rel], self.workspace)
        if code != 0:
            raise GitError(
                f"git checkout 失败：{err.strip()[:200]}。"
                f"注意：未跟踪的新文件无法用本命令还原。"
            )
        return f"已还原 {rel} 到上次提交的状态"
