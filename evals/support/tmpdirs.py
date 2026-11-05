"""把评估过程中的临时目录**收拢到 `.sandbox/`**，不再污染项目根目录。

为什么必须这么做
----------------
这台机器上 `tempfile.gettempdir()` 返回的是**项目目录本身**
（`C:\\Users\\...\\Temp`、`C:\\Windows\\Temp`、`D:\\tmp` 全部
`PermissionError: [WinError 5]`，于是 tempfile 回退到 cwd 并缓存）。

后果：评估里 13 处裸 `tempfile.mkdtemp()` 全部落在仓库根目录。
实测累积了 **544 个 `tmp*` 目录 + 128 个 `desk_eval_*` 目录，756 MB**。
git status 里看不出来（都在 .gitignore 之外但名字太杂），
只有 `ls` 才发现，而且删除时要小心别误伤真实目录。

怎么解决
--------
在评估代码**导入时**把 `tempfile.tempdir` 指到 `<repo>/.sandbox/`。
一处设置，覆盖所有 `mkdtemp()` 调用（包括将来新增的），
比在 13 个调用点上逐个加 `dir=` 更不容易漏。

`.sandbox/` 已在 .gitignore 里，`_safe_rmtree` 也只允许删这个目录下的东西。

用法
----
评估模块顶部导入即可，不需要显式调用：

    from tmpdirs import sandbox_dir, clean_sandbox

命令行清理历史残留：

    python evals/tmpdirs.py --clean
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

# **本文件在 `evals/support/`，比原来多一层。**
# 之前它在 `evals/` 下，两层 dirname 正好到项目根；
# 现在要三层，否则 SANDBOX 会变成 `evals/.sandbox`，
# 而 `_safe_rmtree` 只允许删仓库根的 `.sandbox/` —— 两者对不上就删不掉。
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
SANDBOX = os.path.join(ROOT, ".sandbox")


def sandbox_dir(prefix: str = "") -> str:
    """在 `.sandbox/` 下建一个临时目录并返回路径。

    参数 `prefix` 与 `tempfile.mkdtemp` 一致，便于按用途命名。
    """
    os.makedirs(SANDBOX, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=SANDBOX)


def _install() -> None:
    """把 tempfile 的默认目录改成 `.sandbox/`。

    这是本模块的核心副作用：`tempfile.tempdir` 一旦设上，
    之后所有 `mkdtemp()` / `mkstemp()` 都用它，
    不需要改任何调用点。
    """
    os.makedirs(SANDBOX, exist_ok=True)
    tempfile.tempdir = SANDBOX


def clean_sandbox(verbose: bool = False) -> int:
    """删掉 `.sandbox/` 下的所有内容，返回删除的条目数。

    安全边界：
      - 只动 `.sandbox/` 内部，不删 `.sandbox` 本身
      - 遇到符号链接/junction 只解链，不跟随（见 agent.md 第 28 条）
    """
    if not os.path.isdir(SANDBOX):
        return 0

    removed = 0
    for name in os.listdir(SANDBOX):
        path = os.path.join(SANDBOX, name)
        try:
            if os.path.islink(path):
                os.unlink(path)
            elif os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
            removed += 1
            if verbose:
                print(f"  已删 {name}")
        except OSError as exc:
            print(f"  [跳过] {name}: {exc}")
    return removed


def main() -> int:
    if "--clean" in sys.argv:
        n = clean_sandbox(verbose=True)
        print(f"清理了 {n} 个条目（{SANDBOX}）")
        return 0

    print(f"沙箱目录: {SANDBOX}")
    print(f"gettempdir() 原始值会落在: "
          f"{os.environ.get('TEMP', '(未设)')}")
    print()
    print("导入本模块后，mkdtemp() 都会用上面的沙箱目录。")
    print("清理历史残留: python evals/tmpdirs.py --clean")
    return 0


# 导入即生效 —— 评估模块只要 import 就会把临时目录收拢。
_install()


if __name__ == "__main__":
    raise SystemExit(main())
