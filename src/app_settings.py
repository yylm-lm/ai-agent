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
    # 工作方式：plan（只读+不落盘，先给方案）/ execute（正常执行）。
    "mode": "execute",
    # 改动范围：readonly / workspace / full。与 mode 正交，见 policy.py。
    "permission": "workspace",
    # 最近用过的工作区（最多 8 个，最新的在前）。
    # 选择器打开时先显示它们 —— 大多数人反复用同几个项目目录，
    # 每次从驱动器根点进去是浪费。
    "recent_workspaces": [],
    # 配置格式版本。首次加入时记为 2（早期无此字段的视为 0/1）。
    # 用途：将来改 schema 时，可以按版本号决定迁移路径，
    # 而不是靠"猜这个键存不存在"。
    "settings_version": 2,
}

# 当前程序写入的配置版本。改 DEFAULTS 结构时这个数字要 +1，
# 并在 `_normalize` 里补上对应的迁移逻辑。
CURRENT_SETTINGS_VERSION = 2

# 可被 PUT /api/settings 修改的字段（白名单，防止前端塞未知键）。
#
# 排除在外两类，都由服务端自己维护：
#   `recent_workspaces`  —— remember_workspace 写入；否则用户可以塞任意路径
#   `settings_version`   —— 由代码在写入时决定；允许前端改等于可以伪造版本
EDITABLE = set(DEFAULTS) - {"recent_workspaces", "settings_version"}

_lock = threading.RLock()
# 保存用的临时文件名序号（避免同进程内重名；跨进程用 pid 区分）。
_save_seq = [0]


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

    # 数值类字段：统一走 _coerce_int，**类型错误不能静默用错值**。
    # 上限 4,000,000：大于任何主流模型的窗口，但拦住明显手滑的输入
    # （比如把上下文窗口填成 1 亿）。下限 8192：低于它塞不进
    # system + 一条工具输出。
    out["context_window"] = _coerce_int(
        data.get("context_window"), DEFAULTS["context_window"],
        8192, 4_000_000)

    # 布尔类：必须认字符串 "false"（`bool("false")` 是 True，见 _coerce_bool）
    out["enable_cold_store"] = _coerce_bool(
        data.get("enable_cold_store"), True)
    out["enable_rerank"] = _coerce_bool(
        data.get("enable_rerank"), False)

    out["max_tool_rounds"] = _coerce_int(
        data.get("max_tool_rounds"), DEFAULTS["max_tool_rounds"], 1, 100)

    # 模式与权限：非法值退回默认，不报错（这是 UI 开关，
    # 不该因为一个旧配置或手滑的参数让整个 app 起不来）。
    try:
        from policy import normalize

        out["mode"], out["permission"] = normalize(
            data.get("mode"), data.get("permission"))
    except Exception:
        out["mode"] = DEFAULTS["mode"]
        out["permission"] = DEFAULTS["permission"]

    # 最近工作区：只保留「现在还存在」的绝对路径，去重、截断到 8 个。
    recent_raw = data.get("recent_workspaces")
    recent: list[str] = []
    if isinstance(recent_raw, list):
        for item in recent_raw:
            p = str(item or "").strip()
            if not p:
                continue
            real = os.path.realpath(p)
            if not os.path.isdir(real):
                continue          # 目录已不在：从列表里自然淘汰
            if real in recent:
                continue
            recent.append(real)
            if len(recent) >= 8:
                break
    out["recent_workspaces"] = recent

    # 配置版本：给将来的迁移留锚点。
    # 语义 —— **它标记的是写入时的格式版本，不是"当前程序版本"**。
    # 读旧文件时：版本号小于当前 → 走迁移逻辑（目前只需补默认值，
    # `_normalize` 本身幂等，所以暂时不做额外处理）；大于当前 → 说明
    # 用户用更新的版本写过配置，降级运行时要保守，见下面处理。
    try:
        version = int(data.get("settings_version") or 0)
    except (TypeError, ValueError):
        version = 0
    out["settings_version"] = version if version > 0 else (
        CURRENT_SETTINGS_VERSION)

    # **多字段（DEFAULTS 里没有的键）的处理策略：丢弃。**
    #
    # 选「丢弃」而不是「保留」，理由：
    #   1. 保留会让 `settings.json` 变成"谁都能往里塞"的黑盒，
    #      下一次迁移时无法区分"用户手填的垃圾"与"我们删掉的旧字段"
    #   2. 丢弃是**幂等**的：读一次再写回，文件就自我收敛到当前 schema
    #   3. 未知键无法被程序使用，保留它只有坏处
    # 代价：真删字段时用户的手工配置会丢 —— 但那种字段本来就没有
    # 程序会读它了。**这条策略有断言守着**（见 evals/suites/settings_compat.py）。
    # 实现上靠 `out = dict(DEFAULTS) + 白名单覆盖`，天然只保留已知键。
    return out


def _coerce_bool(value, default: bool) -> bool:
    """把外部输入转成 bool，**认字符串 'false' 为 False**。

    为什么不能直接 `bool(value)`：`bool("false")` 是 True。
    用户在设置页清空/手改配置、或旧版本写过字符串时，
    `"false"` 会被理解成 True —— 表现为「关了重排却还在下模型」。
    实测这是最容易静默出错的一类。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on", "y"):
            return True
        if text in ("0", "false", "no", "off", "n", ""):
            return False
    return default


def _coerce_int(value, default: int, low: int, high: int) -> int:
    """把外部输入转成区间内 int；转不了或越界时用默认值。

    **区分"转不了"与"越界"**：两者都回退默认，但会记在返回值里？
    不 —— 这个函数只返回 int。诊断信息由调用方决定是否暴露。
    关键要求（D1）：**不能静默用错类型**。所以：
      - `"25"`（字符串数字）→ 25（可转换就该转）
      - `"abc"`（非数字）   → default
      - `25.7`（浮点）      → 25（截断，不四舍五入，避免超出意外区间）
      - `True`（bool）      → **不当作 1**：布尔不是数量，回退默认
    """
    if isinstance(value, bool):
        # bool 是 int 的子类，不拦住的话 True 会变成 1
        return default
    try:
        if isinstance(value, float):
            parsed = int(value)
        else:
            parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    if not (low <= parsed <= high):
        return default
    return parsed


def remember_workspace(workspace: str) -> list[str]:
    """把一个工作区记进「最近使用」，返回更新后的列表。

    失败不影响主流程：这是便利功能，不该让保存设置整体失败。
    """
    real = os.path.realpath(workspace)
    try:
        current = load().get("recent_workspaces") or []
    except Exception:
        current = []
    merged = [real] + [p for p in current if p != real]
    merged = merged[:8]
    try:
        with _lock:
            data = load()
            data["recent_workspaces"] = merged
            path = settings_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}._recent.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    except (OSError, ValueError):
        return merged
    return merged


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
    r"""校验并原子写入配置，返回规整后的结果。

    为什么不用 `tempfile.mkstemp()`
    ------------------------------
    实测这台机器上 `tempfile.gettempdir()` 返回的是**项目根目录**
    （`C:\...\Temp`、`C:\Windows\Temp`、`D:\tmp` 全部 PermissionError，
    于是 tempfile 回退到 cwd 并缓存）。而在这个目录里创建临时文件
    会让 `mkstemp()` **永久挂住** —— 不是抛异常，是卡死。

    这个症状极难诊断：`/api/policy` 请求永远不返回，服务端日志一片安静，
    线程栈显示卡在 `tempfile._mkstemp_inner` 里。用户看到的是「点一下
    模式开关，整个 app 就再也没反应了」。

    所以这里改成手写临时文件名 + `os.open(O_CREAT|O_EXCL)`：
      - 不经过 tempfile 的任何全局状态（tempdir 缓存、随机名生成）
      - 失败时立刻抛 OSError，而不是挂起
      - 名字用 pid + 计数器，同一时刻本进程内不会撞名
    """
    merged = validate(patch)
    with _lock:
        path = settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # 与目标文件同目录，保证 os.replace 是原子重命名（跨卷会失败）。
        tmp = f"{path}.{os.getpid()}.{_save_seq[0]}.tmp"
        _save_seq[0] += 1
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(tmp, flags, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            os.replace(tmp, path)
        except OSError as exc:
            # 写不进去要给出可读的原因，而不是让调用方看到裸 OSError。
            raise ValueError(
                f"配置保存失败（{type(exc).__name__}: {exc}）。"
                f"目标目录：{os.path.dirname(path)}"
            ) from exc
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
