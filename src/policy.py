"""模式与权限：决定 agent 这一轮「能做什么」和「要不要问」。

为什么单独一个模块
------------------
这两件事以前散落在三处、而且都不完整：

1. `agent_mvp.CONFIRM_TOOLS` 写死三个工具（write_file / patch_file /
   git_commit），`run_command` 完全不在里面 —— 而 `run_command` 才是
   权限最大的那个（`rm`、`git reset --hard`、`pip install` 都走它）。
   所以「只读」这个承诺当时根本没有实现手段。
2. 没有任何「模式」概念：不存在「先看方案再动手」这个中间态。
3. 前端只能看到一个 `needs_approval` 布尔值，无法表达分级。

本模块把两层拆清楚，**两者正交**：

    模式 mode       —— 怎么工作
      plan          只读 + 不落盘。能读、能搜、能跑只读命令；
                    写操作与非只读命令一律不执行，直接告知「计划模式下不执行」。
      execute       正常执行（是否弹确认由权限决定）。

    权限 permission —— 改动范围
      readonly      只允许只读命令与读文件；写操作直接拒绝。
      workspace     允许在工作区内改；写操作与非只读命令**都要确认**。
      full          允许在工作区内改；写操作自动放行，
                    但非只读命令**仍然要确认**（见下面「为什么不放行命令」）。

6 种组合都成立：计划模式谈权限没意义（反正不执行），
但保留这个维度可以让用户在计划里看到「批准后会用哪个权限」。

为什么不给 full 放行 run_command
--------------------------------
`run_command` 能做 `write_file` 做不了的任何事（删库、改环境、
装包、动工作区外的路径）。一旦自动放行，等于把「完全权限」
解释成「无限制」，而用户点「完全权限」时通常想的是
「别老问我改文件」，不是「随便跑命令」。所以 full 只放行写文件，
命令仍需确认；确实要免确认时走单次「本轮全部同意」。
"""

from __future__ import annotations

# 模式
MODE_PLAN = "plan"
MODE_EXECUTE = "execute"
MODES = (MODE_PLAN, MODE_EXECUTE)
DEFAULT_MODE = MODE_EXECUTE

# 权限
PERM_READONLY = "readonly"
PERM_WORKSPACE = "workspace"
PERM_FULL = "full"
PERMISSIONS = (PERM_READONLY, PERM_WORKSPACE, PERM_FULL)
DEFAULT_PERMISSION = PERM_WORKSPACE

# 写文件类工具（工具名固定，与 agent_mvp.create_coding_tools 一致）
WRITE_TOOLS = frozenset({"write_file", "patch_file"})
# 会改变仓库状态的工具
REPO_TOOLS = frozenset({"git_commit", "git_restore"})
# 执行类工具：权限最大，因为它能间接做任何事
SHELL_TOOLS = frozenset({"run_command"})

MODE_LABELS = {
    MODE_PLAN: "计划模式",
    MODE_EXECUTE: "执行模式",
}
PERMISSION_LABELS = {
    PERM_READONLY: "只读",
    PERM_WORKSPACE: "工作区修改",
    PERM_FULL: "完全权限",
}

MODE_HINTS = {
    MODE_PLAN: "只读取与搜索，不落盘。先给方案，批准后再执行。",
    MODE_EXECUTE: "正常执行；改什么由下方权限决定。",
}
PERMISSION_HINTS = {
    PERM_READONLY: "只能读文件、跑只读命令。任何写操作都会被拒绝。",
    PERM_WORKSPACE: "可以在工作区内改；每次写文件与非只读命令都会先问你。",
    PERM_FULL: "写文件自动放行；非只读命令仍然问你（命令能做写文件做不到的事）。",
}


class PolicyError(Exception):
    """策略拒绝。**不是**工具错误，是要告诉模型「这条路现在走不通」。"""


def normalize(mode: str | None, permission: str | None) -> tuple[str, str]:
    """把外部输入规整成合法值；非法值退回默认，不抛异常。

    宁可回退也不报错：这是 UI 的开关，不该因为一个旧配置
    或手滑的请求参数，让整个 app 起不来。
    """
    m = (mode or "").strip().lower()
    p = (permission or "").strip().lower()
    return (
        m if m in MODES else DEFAULT_MODE,
        p if p in PERMISSIONS else DEFAULT_PERMISSION,
    )


def describe(mode: str, permission: str) -> dict:
    """给前端的完整描述（开关的文案与当前档位都由它驱动）。"""
    m, p = normalize(mode, permission)
    return {
        "mode": m,
        "permission": p,
        "mode_label": MODE_LABELS[m],
        "permission_label": PERMISSION_LABELS[p],
        "mode_hint": MODE_HINTS[m],
        "permission_hint": PERMISSION_HINTS[p],
        "modes": [{"value": k, "label": MODE_LABELS[k],
                   "hint": MODE_HINTS[k]} for k in MODES],
        "permissions": [{"value": k, "label": PERMISSION_LABELS[k],
                         "hint": PERMISSION_HINTS[k]} for k in PERMISSIONS],
    }


def is_write_tool(name: str) -> bool:
    """这个工具会不会改文件/仓库。"""
    return name in WRITE_TOOLS or name in REPO_TOOLS


def check(mode: str, permission: str, tool_name: str,
          tool_args: dict | None = None) -> tuple[bool, str]:
    """判断某次工具调用是否**允许执行**。

    返回 ``(allowed, reason)``；reason 在拒绝时是给模型看的中文说明。

    这里只管「能不能做」，不管「要不要问」—— 后者是
    `needs_approval()` 的职责。分成两个问题是因为它们的答案
    可以不同：`full` 下写文件允许且不问；`workspace` 下允许但要问；
    `readonly` 下根本不允许。
    """
    m, p = normalize(mode, permission)
    name = (tool_name or "").strip()

    # 判 shell 命令的真实性质：`ls` 只读，`rm` 不是。
    # 不按工具名一刀切，否则「只读模式」会连 `ls` 都禁掉。
    command_mode = ""
    if name in SHELL_TOOLS:
        command = str((tool_args or {}).get("command") or "")
        try:
            from tools.shell import check_command

            command_mode = check_command(command)
        except Exception:
            # 命令本身被黑名单拒绝：交给工具自己抛，这里不重复判。
            command_mode = "write"

    write_action = is_write_tool(name)
    shell_write = name in SHELL_TOOLS and command_mode == "write"

    # 计划模式：只读，且不落盘。只读命令仍可跑（看测试结果、看 git log）。
    if m == MODE_PLAN:
        if write_action or shell_write:
            return False, (
                f"计划模式下不执行改动：{name}。"
                "请改为**输出方案**：说明你打算改哪个文件、改成什么、"
                "为什么这样改，以及跑什么来验证；"
                "用户看过后切到执行模式，你再来做这一步。"
            )
        return True, ""

    # 只读权限：与计划模式同样严格，但语义是「用户不许你改」。
    if p == PERM_READONLY:
        if write_action or shell_write:
            return False, (
                f"当前是「只读」权限：{name} 会改动工作区，已被拒绝。"
                "如果确实需要改，请让用户把权限切到「工作区修改」。"
            )
        return True, ""

    return True, ""


def needs_approval(mode: str, permission: str, tool_name: str,
                   tool_args: dict | None = None) -> bool:
    """这次调用要不要弹确认。

    规则（与模块顶部的说明一致）：

    | 动作 \\ 权限 | readonly | workspace | full |
    |---|---|---|---|
    | 写文件       | 不执行   | 问        | 不问 |
    | 非只读命令   | 不执行   | 问        | **问** |
    | git_commit   | 不执行   | 问        | 问 |
    | 只读         | 不问     | 不问      | 不问 |

    注意 full 下 `git_commit` 仍然要问：它把改动固化进历史，
    和「改一个文件」不是同一量级的决定。
    """
    m, p = normalize(mode, permission)
    name = (tool_name or "").strip()

    if m == MODE_PLAN or p == PERM_READONLY:
        # 这两种档位下写操作根本不会执行，不需要问。
        return False

    if name in SHELL_TOOLS:
        command = str((tool_args or {}).get("command") or "")
        try:
            from tools.shell import check_command

            return check_command(command) == "write"
        except Exception:
            return True        # 判不出来就当写操作，宁可多问一次

    if name in REPO_TOOLS:
        return True            # git_commit / git_restore 总是要确认

    if name in WRITE_TOOLS:
        return p != PERM_FULL  # 只有完全权限才自动放行写文件

    return False
