"""桌面 app 的本地配置存储（模型 API + 工作区 + 检索开关）。

为什么单独一个模块
------------------
CLI 版本的密钥来自 `.env`，那是「开发者本机」的做法。做成可下载的 app 后，
每个用户要自己填 base_url / api_key / model，并且这些值会变（换供应商、
换模型、换要改的项目）。所以配置必须是**运行时可变 + 持久化**的。

存储位置
--------
`%LOCALAPPDATA%/AgentDesk`（Windows）或 `~/.local/share/agentdesk`（其他平台），
可用环境变量 `AGENT_DATA_DIR` 覆盖。**不在仓库目录里**，避免 settings.json
（含 API key）被误提交。

安全说明
--------
API key 以明文存本地 JSON（与 GUI 客户端存 token 的做法一致）。
本模块不打印 key，`public_view()` 返回打码后的值，避免 key 出现在
前端、日志、截图里。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading

APP_NAME = "AgentDesk"
SETTINGS_FILE = "settings.json"

# 启动时的工作目录：作为「工作区」的默认值。
# 必须在任何 chdir 之前捕获，否则会拿到数据目录。
_LAUNCH_CWD = os.getcwd()

DEFAULTS: dict = {
    # OpenAI 兼容接口。DeepSeek / OpenAI / Ollama / 自建网关都是这个形状。
    "base_url": "https://api.deepseek.com",
    "api_key": "",
    "model": "deepseek-flash",
    # agent 允许改动的项目目录。空 = 用启动目录。
    "workspace": "",
    # 模型上下文窗口：决定「多少 token 触发压缩」。
    "context_window": 1_048_576,
    # 冷存储（历史检索）。**app 里默认关闭**：
    #   1. 它要首次下载约 91MB 的 embedding 模型（本机 HuggingFace 不通）
    #   2. 用户只是下载 app 试用时，不该先卡在一个下载上
    # 需要时在设置页打开即可（models 目录已有缓存时打开几乎无成本）。
    "enable_cold_store": False,
    # Cross-Encoder 重排：额外 1GB 模型，默认关（见 cold_store 的说明）。
    "enable_rerank": False,
    # 单轮工具调用上限。
    "max_tool_rounds": 25,
}

# 可被 PUT /api/settings 修改的字段（白名单，防止前端塞未知键）。
EDITABLE = set(DEFAULTS)

_lock = threading.RLock()


def data_dir() -> str:
    """数据目录：环境变量 > 平台默认位置。"""
    env = (os.environ.get("AGENT_DATA_DIR") or "").strip()
    if env:
        path = os.path.abspath(env)
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        path = os.path.join(base, APP_NAME)
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(
            os.path.expanduser("~"), ".local", "share")
        path = os.path.join(base, APP_NAME.lower())
    os.makedirs(path, exist_ok=True)
    return path


def settings_path() -> str:
    return os.path.join(data_dir(), SETTINGS_FILE)


def default_workspace() -> str:
    return os.path.realpath(_LAUNCH_CWD)


def _seed_from_env() -> dict:
    """首次运行时，如果环境里有 DEEPSEEK_API_KEY，就预先填上。

    只是为了少一步手工输入；没有也不影响使用。
    会顺带读取程序目录下的 `.env`（CLI 版本就在用它），
    这样老用户升级到图形界面后不用重新填 key。
    """
    seed: dict = {}
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        try:
            from dotenv import dotenv_values

            # `.env` 在项目根，本文件在 `src/` —— 用 paths 取，别数层级
            from paths import ENV_FILE

            env_path = ENV_FILE
            if os.path.exists(env_path):
                values = dotenv_values(env_path)
                key = (values.get("DEEPSEEK_API_KEY") or "").strip()
        except Exception:
            key = ""
    if key:
        seed["api_key"] = key
    return seed


def load() -> dict:
    """读配置。文件不存在或损坏时返回默认值，不抛异常。"""
    with _lock:
        data = dict(DEFAULTS)
        data.update(_seed_from_env())
        data["workspace"] = default_workspace()

        path = settings_path()
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    stored = json.load(f)
                if isinstance(stored, dict):
                    for key, value in stored.items():
                        if key in EDITABLE:
                            data[key] = value
            except (OSError, ValueError):
                # 配置文件坏了不阻塞启动：用默认值，用户可以在设置页重填。
                pass
        return _normalize(data)


def _normalize(data: dict) -> dict:
    """把外部输入规整成可用形态（类型/范围）。"""
    out = dict(DEFAULTS)

    out["base_url"] = str(data.get("base_url") or DEFAULTS["base_url"]).strip()
    out["api_key"] = str(data.get("api_key") or "").strip()
    out["model"] = str(data.get("model") or DEFAULTS["model"]).strip()

    workspace = str(data.get("workspace") or "").strip()
    if workspace:
        workspace = os.path.realpath(workspace)
    out["workspace"] = workspace or default_workspace()

    try:
        window = int(data.get("context_window") or 0)
    except (TypeError, ValueError):
        window = 0
    # 低于 8k 的窗口无法容纳 system + 工具输出，直接兜底。
    out["context_window"] = window if window >= 8192 else DEFAULTS["context_window"]

    out["enable_cold_store"] = bool(data.get("enable_cold_store", True))
    out["enable_rerank"] = bool(data.get("enable_rerank", False))

    try:
        rounds = int(data.get("max_tool_rounds") or 0)
    except (TypeError, ValueError):
        rounds = 0
    out["max_tool_rounds"] = rounds if 1 <= rounds <= 100 else DEFAULTS["max_tool_rounds"]
    return out


def validate(patch: dict) -> dict:
    """校验前端提交的配置，返回规整后的完整配置。

    只做「能不能用」的检查，不做网络探测（那是 /api/settings/test 的职责）。
    """
    if not isinstance(patch, dict):
        raise ValueError("配置必须是对象")

    merged = load()
    for key in EDITABLE:
        if key in patch:
            merged[key] = patch[key]
    merged = _normalize(merged)

    if not merged["base_url"].startswith(("http://", "https://")):
        raise ValueError("base_url 必须以 http:// 或 https:// 开头")
    if not merged["model"]:
        raise ValueError("model 不能为空")
    if not os.path.isdir(merged["workspace"]):
        raise ValueError(f"工作区不存在或不是目录：{merged['workspace']}")
    return merged


def save(patch: dict) -> dict:
    """校验并原子写入配置，返回规整后的结果。"""
    merged = validate(patch)
    with _lock:
        path = settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # 先写临时文件再 replace：中途崩溃不会留下半个 JSON。
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(merged, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return merged


def public_view(settings: dict | None = None) -> dict:
    """给前端的视图：**不带明文 key**，只给打码值与「是否已配置」。"""
    data = dict(settings or load())
    key = data.get("api_key") or ""
    data["api_key"] = ""
    data["has_api_key"] = bool(key)
    data["api_key_hint"] = (
        f"{key[:4]}…{key[-4:]}" if len(key) >= 12 else ("已配置" if key else "")
    )
    data["data_dir"] = data_dir()
    return data


def apply_workspace_env(workspace: str) -> None:
    """让 tools_fs 使用指定工作区。

    两种生效路径：
      1. 首次 import 前设 `AGENT_WORKSPACE` 环境变量（tools_fs 启动时读）；
      2. 已 import 过，就直接改模块全局 —— `resolve_path()` 每次调用
         都读 `WORKSPACE_ROOT`，所以运行中切换立刻生效。
    """
    real = os.path.realpath(workspace)
    os.environ["AGENT_WORKSPACE"] = real
    module = sys.modules.get("tools_fs")
    if module is None:
        try:
            import tools_fs as module  # noqa: F401
        except Exception:
            return
    setattr(module, "WORKSPACE_ROOT", real)
