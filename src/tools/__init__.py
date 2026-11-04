"""文件 / 终端 / git 工具。

这三个模块原本在仓库根（`tools_fs.py` / `tools_shell.py` / `tools_git.py`），
现在收进 `src/tools/`。

**注意**：`tools/` 这个目录名和根目录的 `scripts/` 不同 ——
`scripts/` 放给人和 CI 用的命令（建索引、重跑退化验证），
`src/tools/` 放 agent **运行时调用的工具**。两者不要混。
"""

from .fs import FileTools, PathError, resolve_path
from .git import GitError, GitTools
from .shell import CommandError, ShellTools

__all__ = [
    "FileTools", "PathError", "resolve_path",
    "ShellTools", "CommandError",
    "GitTools", "GitError",
]
