"""项目路径的唯一来源。

为什么必须集中
--------------
改造前有 **13 处**文件用
`os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
自己推导项目根。只要文件挪一层目录，这个式子就指向错的层级，
结果是模型缓存、`.env`、`.agent_data/` 全部找不到 ——
而且**报错信息不会提到路径推导**，只会说「模型加载失败」
或「API key 缺失」，排查起来很痛苦。

所以：**任何需要项目根的代码都从这里取**，不要自己数层级。

目录约定
--------
    PROJECT_ROOT/        仓库根
    PROJECT_ROOT/src/    可执行代码
    PROJECT_ROOT/evals/  评估
    PROJECT_ROOT/scripts/ 给人和 CI 的命令
    PROJECT_ROOT/.agent_data/  运行时数据（checkpoint / 冷存储 / 索引）
"""

from __future__ import annotations

import os

# 本文件永远在 `<项目根>/src/paths.py`，所以上两级就是项目根。
# **只在这里数层级**，其他地方一律 import 本模块。
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")
EVALS_DIR = os.path.join(PROJECT_ROOT, "evals")
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
WEB_DIR = os.path.join(PROJECT_ROOT, "web")

# 运行时数据目录（checkpoint / 冷存储 / 滚动状态 / 代码索引）
DATA_DIR = os.path.join(PROJECT_ROOT, ".agent_data")

# 本地模型缓存。**必须在项目内，不能放 %TEMP%** ——
# 本机 HuggingFace 时通时不通，模型一旦被清掉可能重下不了。
MODELS_DIR = os.path.join(PROJECT_ROOT, ".models")
FASTEMBED_CACHE_DIR = os.path.join(MODELS_DIR, "fastembed_cache")

# HuggingFace 元数据缓存
HF_HOME = os.path.join(PROJECT_ROOT, ".hf_home")

# 评估用的临时目录沙箱
SANDBOX = os.path.join(PROJECT_ROOT, ".sandbox")

# 密钥文件
ENV_FILE = os.path.join(PROJECT_ROOT, ".env")


def ensure_dir(path: str) -> str:
    """确保目录存在并返回它。"""
    os.makedirs(path, exist_ok=True)
    return path


def bootstrap() -> None:
    """把 `src/` 加进 sys.path，并注册旧模块名的别名。

    `src/tools/*.py` 这类子包里的模块需要 import `paths`，
    但它们启动时 `src/` 未必在 path 上（取决于调用方怎么启动）。

    **别名是过渡设施**：重组前工具模块在仓库根、叫
    `tools_fs` / `tools_shell` / `tools_git`，代码里有几十处引用。
    注册别名让新旧写法都能跑，便于分批替换、每批验证。
    替换完所有引用后删掉 `src/tools/_compat.py` 和这里的调用。

    幂等，随便调多少次都安全。
    """
    import sys

    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)

    # 注册旧模块名（失败就算了：可能调用方已经不在用旧名）
    try:
        from tools import _compat  # noqa: F401
    except Exception:  # noqa: BLE001
        pass

