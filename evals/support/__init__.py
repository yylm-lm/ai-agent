"""评估的辅助设施。

这里放的是**被套件依赖**的东西，不是可独立运行的检查：

    results.py    结果收集（Results）与颜色常量
    thresholds.py 达标线常量（guard_frozen 也从这里比对）
    tmpdirs.py    把临时目录收拢到 .sandbox/
    guard_frozen.py 冻结阈值守卫
    fake_llm_server.py 离线假 LLM（桌面 app 套件用）

可独立运行的检查在 `evals/checks/`，数据在 `evals/data/`。
"""

from __future__ import annotations

# 导入即生效：把 tempfile 的默认目录指到 .sandbox/
# **必须最先导入**，否则后面任何 mkdtemp() 都会落到项目根目录。
from . import tmpdirs  # noqa: F401
