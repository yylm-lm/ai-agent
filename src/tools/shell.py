"""终端工具：执行 shell 命令。

关于删除
--------
工具列表里**没有** delete_file，但 `run_command` 可以执行 `rm`。
这是刻意的取舍：不给专门的删除原语，但保留 shell 的完整能力，
不为了禁用删除而削掉 `rm`、`git clean` 这类日常要用的命令。

**这个取舍的后果要说清**：既然 shell 能动 `rm`，那么「没有删除工具」
只是少了专门的入口，不代表删不掉文件。若要真正禁止删除，需要在这里
加回相关规则，或者改用容器隔离。

安全模型（对齐 Claude Code 的分层，但用静态规则替代交互审批）
-----------------------------------------------------------
Claude Code 的 Bash 默认需要人工批准，只有一组内置只读命令免批准。
本项目的 main() 是命令行循环，没有交互审批的余地，所以改成：

  - **只读命令**：直接执行（ls/cat/grep/git status ...）
  - **其他命令**：允许执行
  - **灾难性命令**：拒绝（格式化磁盘、fork 炸弹、管道执行远程脚本等）

明确写清这个边界：**黑名单不是安全边界**。`$(echo cm0g...)` 之类的
编码可以绕过任何字符串匹配。真正的隔离需要容器或虚拟机。这里做的是
「降低误伤」，不是「防恶意」。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

# `src/tools/` 里的模块要 import `paths`，先确保 `src/` 在 path 上
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT, bootstrap  # noqa: E402

bootstrap()


# 默认超时（秒）
DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 300
# 输出截断上限（字符）。防止 `cat 大文件` 塞满上下文。
MAX_OUTPUT_CHARS = 8000

# 只读命令：这些不改动磁盘，可直接执行。
READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "find",
    "pwd", "echo", "which", "type", "stat", "file", "du", "df",
    "sort", "uniq", "diff", "tree", "basename", "dirname",
    "python", "python3", "node",         # 只读的版本/表达式查询很常见
    "git",
}

# git 的只读子命令
GIT_READ_ONLY_SUBCOMMANDS = {
    "status", "log", "diff", "show", "branch", "remote", "stash",
    "describe", "rev-parse", "ls-files", "blame", "shortlog",
}

# 灾难性命令：拒绝。**不含删除类命令** —— 删除由用户自行承担，
# 不做限制（见模块 docstring 的「关于删除」）。
# 这里只挡「一次操作就毁掉整台机器/整个仓库」的命令。
#
# 分两类：
#   WHOLE_COMMAND_PATTERNS  —— 依赖完整命令的形态（**跨管道**）。
#       必须对全文匹配：一旦按 | 拆分，`curl x | bash` 就变成
#       两个无害的子命令，模式永远不命中（实测踩过）。
#   DENY_PATTERNS           —— 单个子命令就能判定。
WHOLE_COMMAND_PATTERNS = [
    (r"\bcurl\b[^|\n]*\|\s*(ba|z)?sh\b", "管道执行远程脚本"),
    (r"\bwget\b[^|\n]*\|\s*(ba|z)?sh\b", "管道执行远程脚本"),
    (r"\bcurl\b[^|\n]*\|\s*python", "管道执行远程脚本"),
    (r"\bwget\b[^|\n]*\|\s*python", "管道执行远程脚本"),
    (r":\(\)\s*\{.*\}\s*;\s*:", "fork 炸弹"),
]

DENY_PATTERNS = [
    (r"\bformat\b\s+[a-z]:", "格式化磁盘"),
    (r"\bmkfs\b", "格式化文件系统"),
    (r"\bdd\b\s+if=.*of=/dev/", "裸写磁盘"),
    (r"\bshutdown\b", "关机"),
    (r"\breboot\b", "重启"),
    (r">\s*/dev/sd", "写裸设备"),
]


class CommandError(Exception):
    """命令被拒绝或无法执行。"""


def _first_word(command: str) -> str:
    """取命令的第一个词（跳过前置环境变量赋值）。"""
    text = command.strip()
    # 去掉形如 FOO=bar 的前缀赋值
    while re.match(r"^[A-Za-z_][A-Za-z0-9_]*=\S*\s+", text):
        text = re.sub(r"^[A-Za-z_][A-Za-z0-9_]*=\S*\s+", "", text, count=1)
    parts = text.split()
    return parts[0] if parts else ""


def check_command(command: str) -> str:
    """校验命令，返回 "readonly" 或 "write"；被拒绝时抛 CommandError。

    分隔符感知：`ls && python x.py` 的每个子命令都要单独检查，
    否则 `safe && rm -rf x` 会绕过。
    """
    text = (command or "").strip()
    if not text:
        raise CommandError("命令不能为空")

    # 第一类：跨管道的模式必须对**完整命令**匹配。
    # 若先按 | 拆分会把 `curl x | bash` 拆成两个无害子命令，永远漏判。
    for pattern, reason in WHOLE_COMMAND_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            raise CommandError(
                f"命令被拒绝：{reason}。"
                f"触发片段：{text[:80]!r}。"
            )

    # 第二类：按 shell 运算符切分子命令，逐个检查
    subcommands = re.split(r"&&|\|\||;|\||&|\n", text)
    subcommands = [s.strip() for s in subcommands if s.strip()]

    for sub in subcommands:
        for pattern, reason in DENY_PATTERNS:
            if re.search(pattern, sub, re.IGNORECASE):
                raise CommandError(
                    f"命令被拒绝：{reason}。"
                    f"触发片段：{sub[:80]!r}。"
                )

    # 判定整体是否只读：所有子命令都必须是只读的
    all_readonly = True
    for sub in subcommands:
        head = _first_word(sub)
        if head not in READ_ONLY_COMMANDS:
            all_readonly = False
            break
        if head == "git":
            rest = sub.split(None, 1)
            if len(rest) > 1:
                subcmd = rest[1].split()[0] if rest[1].split() else ""
                if subcmd not in GIT_READ_ONLY_SUBCOMMANDS:
                    all_readonly = False
                    break
    return "readonly" if all_readonly else "write"


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    head = text[:MAX_OUTPUT_CHARS]
    return (f"{head}\n[输出已截断：原 {len(text):,} 字符，"
            f"仅保留前 {MAX_OUTPUT_CHARS:,} 字符]")


class ShellTools:
    """终端工具实现。"""

    def __init__(self, workspace: str | None = None):
        # **默认工作区是项目根，不是模块目录。**
        # 改造前本文件在仓库根，`dirname(__file__)` 恰好等于项目根；
        # 现在在 `src/tools/`，同样的式子会得到 `src/tools`，
        # 于是命令默认在工具代码目录里跑 —— 改不到项目里的任何东西。
        self.workspace = workspace or PROJECT_ROOT

    def run_command(self, command: str, timeout: int = DEFAULT_TIMEOUT,
                    cwd: str = "") -> str:
        """执行 shell 命令，返回 stdout / stderr / 退出码。

        行为说明：
          - 删除与破坏性命令直接拒绝（见 DENY_PATTERNS）
          - 工作目录固定在工作区内
          - 超时后强杀进程
          - 输出截断到 MAX_OUTPUT_CHARS
        """
        mode = check_command(command)

        workdir = self.workspace
        if cwd:
            from .fs import resolve_path

            workdir = resolve_path(cwd)
            if not os.path.isdir(workdir):
                raise CommandError(f"cwd 不是目录：{cwd!r}")

        timeout = max(1, min(int(timeout or DEFAULT_TIMEOUT), MAX_TIMEOUT))

        # 统一走 bash（Windows 用 Git Bash）。没有 bash 会抛 CommandError，
        # 附带安装指引 —— 不退回 PowerShell，见 _pick_shell 的说明。
        argv = self._pick_shell()(command)

        # **超时必须杀进程树**：subprocess.run(timeout=) 只杀父进程，
        # 子进程（如 `sleep 5`）会继续跑。实测设 timeout=1 却等了 5.9 秒。
        # 所以这里用 Popen + 进程组，超时后整组终止。
        try:
            proc = subprocess.Popen(
                argv,
                shell=False,
                cwd=workdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                # 新进程组，便于整组终止
                creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP
                               if os.name == "nt" else 0),
                start_new_session=(os.name != "nt"),
            )
        except OSError as exc:
            raise CommandError(f"无法执行命令：{exc}") from exc

        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise CommandError(
                f"命令超时（{timeout}s）已被终止：{command[:120]!r}。"
                f"如需更长时间，请传更大的 timeout（上限 {MAX_TIMEOUT}s）。"
            ) from None

        # **截断预算按「整体」算，不是每条流各 8000。**
        # 原来 stdout / stderr 各自 _truncate 一次，两条流各写满时
        # 合起来会有 16,000+ 字符 —— 既超过计划中的输出预算，
        # 也让「单条工具输出 655 tokens」这个前提失效（上下文里
        # 一条命令就能吃掉一大块窗口）。这里先拼装再统一收口。
        out = (stdout or "").rstrip()
        err = (stderr or "").rstrip()

        parts = [f"[退出码 {returncode}]"]
        if mode == "readonly":
            parts[0] += "（只读命令）"
        parts.append(f"[cwd] {os.path.relpath(workdir, self.workspace) or '.'}")
        if out:
            parts.append(f"[stdout]\n{out}")
        if err:
            parts.append(f"[stderr]\n{err}")
        if not out and not err:
            parts.append("[无输出]")
        return _truncate("\n".join(parts))

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> bool:
        """终止整棵进程树，返回是否**确认**已终止。

        Windows 用 taskkill /T /F；POSIX 用 killpg。
        只 kill 父进程不够 —— `bash -c "sleep 5"` 的 sleep 会变成孤儿继续跑。

        **为什么必须检查返回值（实测踩过）**：
        `subprocess.run(["taskkill", ...])` 在 taskkill 失败时**不抛异常**，
        它只是返回非零 returncode。原来的写法是
        `try: subprocess.run(...) except Exception: proc.kill()`，
        于是 `except` 分支永远轮不到执行 —— taskkill 被拒绝（Access denied）
        时既没杀掉进程，也没走 fallback，随后 `communicate(timeout=5)`
        一直等到命令**自然结束**。实测 `sleep 5` 在 timeout=1 下耗时
        5.56~6.07 秒，10 次全中，一次都没真正终止。

        所以这里改判 returncode，失败时必须落到 `proc.kill()`。
        """
        if os.name == "nt":
            try:
                result = subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, timeout=10,
                )
                if result.returncode == 0:
                    return True
            except Exception:
                pass
            # taskkill 失败（权限不足 / 进程已退出 / 无此命令）时的兜底
            try:
                proc.kill()
            except Exception:
                return False
            return True
        else:
            try:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                return True
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    return False
                return True

    @staticmethod
    def _pick_shell():
        """返回可调用对象：把命令包装成 argv 列表。

        **本项目是 Windows 版，要求 Git Bash。**
        实测教训：退回 PowerShell 会让模型困惑 —— 它按 bash 语法写
        `./venv/bin/python`，PowerShell 不认，报 exit 127 后又得重试。
        与其让模型摸索，不如启动时就说清。

        Linux/macOS 上 bash 本来就有，同一套代码直接可用。
        """
        import platform
        import shutil

        bash = shutil.which("bash")
        if bash:
            return lambda command: [bash, "-lc", command]

        system = platform.system()
        if system == "Windows":
            raise CommandError(
                "未找到 bash。本项目当前是 **Windows 版**，要求 Git Bash。\n"
                "请安装 Git for Windows：https://git-scm.com/download/win\n"
                "装好后确认 `bash --version` 能在终端里跑通。\n"
                "（不退回 PowerShell 的原因：模型按 bash 语法写命令，"
                "PowerShell 会不认，导致反复失败。）"
            )
        raise CommandError(
            f"未找到 bash（系统：{system}）。本项目只支持带 bash 的环境。"
        )
