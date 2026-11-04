"""旧模块名的兼容层。

背景
----
重组把三个工具模块从仓库根挪进了 `src/tools/`：

    tools_fs.py     -> src/tools/fs.py
    tools_shell.py  -> src/tools/shell.py
    tools_git.py    -> src/tools/git.py

但代码里还有几十处 `from tools_fs import ...`。一次性全改容易漏，
而漏掉的表现是 `ModuleNotFoundError`，跑评估才会发现。

所以这里注册**别名**：`import tools_fs` 仍然可用，实际指向新位置。
这样迁移期间新旧写法都能跑，可以分批替换、每批都验证。

**最终目标是把这些别名删掉** —— 它们是过渡设施，不是长期方案。
替换完所有引用后，删除本文件并跑一遍评估确认无残留。
"""

from __future__ import annotations

import sys

from . import fs, git, shell

# 旧名 -> 新模块
_ALIASES = {
    "tools_fs": fs,
    "tools_shell": shell,
    "tools_git": git,
}

for _old, _mod in _ALIASES.items():
    if _old not in sys.modules:
        sys.modules[_old] = _mod
