"""文件 / 终端 / git 工具。

这三个模块原本在仓库根（`tools_fs.py` / `tools_shell.py` / `tools_git.py`），
现在收进 `src/tools/`。

**注意**：`tools/` 这个目录名和根目录的 `scripts/` 不同 ——
`scripts/` 放给人和 CI 用的命令（建索引、重跑退化验证），
`src/tools/` 放 agent **运行时调用的工具**。两者不要混。
"""

from .fs import FileTools, PathError, resolve_path, set_workspace_root
from .git import GitError, GitTools
from .shell import CommandError, ShellTools

# **不要 re-export `WORKSPACE_ROOT`。**
# 它是模块级变量，`from .fs import WORKSPACE_ROOT` 拿到的是 import 那一刻的
# 快照；`set_workspace_root()` 之后它不会更新 —— 用的人会以为是当前值，
# 实际是旧值。要读当前值就 `from tools.fs import WORKSPACE_ROOT` 在
# **调用时**读模块属性，或者直接用 `set_workspace_root()` 的返回值。
__all__ = [
    "FileTools", "PathError", "resolve_path", "set_workspace_root",
    "ShellTools", "CommandError",
    "GitTools", "GitError",
]
