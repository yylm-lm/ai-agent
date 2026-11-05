"""滚动状态：事件驱动 + 确定性钩子（不调用模型）。

设计
----
目标：让模型不必从对话流水里翻结论，而能直接读到「当前状态」。

**为什么不用模型生成**
  额外调用（每轮或每 N 轮）、结果不稳定、还要处理失败降级。
  而 coding agent 的关键状态都能从**工具调用**里确定性提取。

**四类事件**
  1. 文件修改（File Edit）：工具名为 write/patch/edit 类
     → 记录路径 + 变更摘要
  2. 命令执行（Command & Error）：工具名为 bash/run 类
     → 记录命令 + 是否报错 + 错误摘要
  3. 核心决策（Decision）：无确定性来源（模型内心活动不可观测）
     → 通过专用工具 `record_decision` 显式写入
  4. 待办流转（TODO）：通过 `todo_write` 工具
     → 打钩旧的、更新当前焦点

**关键判断：报错不能看 status**
  实测 `ToolMessage.status == "success"` 但内容是
  `error TS2304: Cannot find name 'foo'`。
  必须看内容特征。
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Any

# ---- 工具名分类 ----
# 注意：只做**前缀/子串匹配**，不要求精确名单，
# 因为不同框架的工具命名差异很大（write_file / Write / fs_write ...）。
FILE_EDIT_TOOLS = (
    "write_file", "patch_file", "edit_file", "edit", "write", "patch",
    "apply_patch", "create_file", "delete_file", "str_replace",
)
COMMAND_TOOLS = (
    "bash", "shell", "run_command", "exec", "terminal", "command",
    "pytest", "npm", "run_tests",
)
TODO_TOOLS = ("todo_write", "todos", "todo", "task_write")
DECISION_TOOLS = ("record_decision", "decide", "note_decision")

# 报错特征。**不看 ToolMessage.status**——实测报错时它也常是 "success"。
# 必须覆盖各工具链的真实输出格式：
#   TS/JS  -> "error TS2304", "npm ERR! code ELIFECYCLE"
#   Python -> "Traceback (most recent call last)"
#   Go/Rust-> "panic", "error[E0308]"
#
# 实测踩过：漏了 "err!" 导致 npm 的报错被判为成功。
ERROR_PATTERNS = (
    "error", "err!", "exception", "traceback", "failed", "failure",
    "cannot find", "not found", "undefined", "syntaxerror",
    "typeerror", "nameerror", "assertionerror", " panic",
)

# 单条事件摘要的最大长度
MAX_DETAIL_LEN = 200
# 状态里每类最多保留多少条（防止无限增长）
MAX_EVENTS_PER_KIND = 30
# 错误堆栈最多保留多少行
MAX_ERROR_LINES = 5


def _is_tool_name(name: str, candidates: tuple[str, ...]) -> bool:
    n = (name or "").lower()
    return any(c in n for c in candidates)


def _truncate(text: str, limit: int = MAX_DETAIL_LEN) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= limit else t[: limit - 1] + "…"


def looks_like_error(content: str) -> bool:
    """判断工具输出是否表示失败。

    **不能用 ToolMessage.status** —— 实测报错时 status 仍是 "success"。
    """
    text = str(content or "")
    if not text.strip():
        return False
    low = text.lower()
    return any(p in low for p in ERROR_PATTERNS)


def extract_error_summary(content: str) -> str:
    """从报错输出里提取核心信息（前几行，通常是异常类型 + 消息）。"""
    lines = [ln.rstrip() for ln in str(content or "").splitlines() if ln.strip()]
    # 优先找含 error/exception 的行
    picked = [ln for ln in lines if looks_like_error(ln)][:MAX_ERROR_LINES]
    if not picked:
        picked = lines[:MAX_ERROR_LINES]
    return _truncate(" | ".join(picked))


@dataclass
class RollingState:
    """一次会话的滚动状态。"""

    thread_id: str = ""
    # 文件修改：[{path, action, detail}]
    edits: list[dict] = field(default_factory=list)
    # 命令执行：[{command, ok, detail}]
    commands: list[dict] = field(default_factory=list)
    # 决策：[{text}]
    decisions: list[dict] = field(default_factory=list)
    # 待办：[{text, done}]
    todos: list[dict] = field(default_factory=list)
    # 当前焦点（最近在做什么）
    focus: str = ""
    # 最近一次未解决的报错
    last_error: str = ""
    # 已处理到的消息序号（增量提取用）
    cursor: int = 0

    def to_dict(self) -> dict:
        return {
            "thread_id": self.thread_id,
            "edits": self.edits,
            "commands": self.commands,
            "decisions": self.decisions,
            "todos": self.todos,
            "focus": self.focus,
            "last_error": self.last_error,
            "cursor": self.cursor,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RollingState":
        return cls(
            thread_id=d.get("thread_id", ""),
            edits=list(d.get("edits") or []),
            commands=list(d.get("commands") or []),
            decisions=list(d.get("decisions") or []),
            todos=list(d.get("todos") or []),
            focus=d.get("focus", "") or "",
            last_error=d.get("last_error", "") or "",
            cursor=int(d.get("cursor") or 0),
        )

    @property
    def is_empty(self) -> bool:
        return not (self.edits or self.commands or self.decisions
                    or self.todos or self.focus or self.last_error)

    def render(self) -> str:
        """渲染成给模型看的状态摘要。只输出非空部分。"""
        lines: list[str] = []
        if self.focus:
            lines.append(f"**当前焦点**：{self.focus}")

        open_todos = [t for t in self.todos if not t.get("done")]
        done_todos = [t for t in self.todos if t.get("done")]
        if open_todos or done_todos:
            lines.append("")
            lines.append("**待办**：")
            for t in done_todos[-5:]:
                lines.append(f"- [x] {t['text']}")
            for t in open_todos:
                lines.append(f"- [ ] {t['text']}")

        if self.last_error:
            lines.append("")
            lines.append(f"**最近报错**：{self.last_error}")

        if self.edits:
            lines.append("")
            lines.append("**已改文件**：")
            # 同一文件只显示最新一次，避免刷屏
            seen: dict[str, dict] = {}
            for e in self.edits:
                seen[e.get("path", "?")] = e
            for path, e in list(seen.items())[-8:]:
                detail = e.get("detail") or ""
                lines.append(f"- `{path}` {detail}".rstrip())

        if self.commands:
            lines.append("")
            lines.append("**执行过的命令**：")
            for c in self.commands[-5:]:
                mark = "✗" if not c.get("ok") else "✓"
                lines.append(f"- {mark} `{_truncate(c.get('command', ''), 60)}`")

        if self.decisions:
            lines.append("")
            lines.append("**关键决策**：")
            for d in self.decisions[-8:]:
                lines.append(f"- {d['text']}")

        return "\n".join(lines)


class RollingStateStore:
    """滚动状态的持久化（SQLite）。

    为什么持久化：内存字典进程重启即丢（现有 `_summary_cache` 就是这样），
    而状态应该跨重启存活 —— 它代表「这个会话到哪儿了」。
    """

    def __init__(self, db_path: str = "rolling.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.RLock()
        with self._lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rolling_state (
                    thread_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self.conn.commit()

    def load(self, thread_id: str) -> RollingState:
        with self._lock:
            row = self.conn.execute(
                "SELECT payload FROM rolling_state WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if not row:
            return RollingState(thread_id=thread_id)
        try:
            return RollingState.from_dict(json.loads(row[0]))
        except Exception:
            return RollingState(thread_id=thread_id)

    def save(self, state: RollingState) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO rolling_state(thread_id, payload, updated_at) "
                "VALUES (?, ?, datetime('now')) "
                "ON CONFLICT(thread_id) DO UPDATE SET "
                "payload = excluded.payload, updated_at = excluded.updated_at",
                (state.thread_id, json.dumps(state.to_dict(),
                                             ensure_ascii=False)),
            )
            self.conn.commit()

    def update(self, thread_id: str, mutate) -> RollingState:
        """**原子**更新：读 → 改 → 写 全在同一把锁内。

        为什么需要这个方法
        ------------------
        `load()` 和 `save()` 各自有锁，但**两者之间没有**。
        典型的并发写法：

            state = store.load(tid)      # 线程 A 读到 26 条
            state.edits.append(...)      # 线程 B 也读到 26 条
            store.save(state)            # B 先写（27 条），A 后写（27 条）
                                          # → 丢了一条

        实测：8 线程 × 20 次「读改写」，期望 160 条，实际只剩 **26 条**（丢 84%）。

        这个方法把三步合到同一把锁内，调用方只需要传一个修改函数：

            store.update(tid, lambda s: s.edits.append({...}))

        Args:
            thread_id: 会话标识。
            mutate: 接收 RollingState，就地修改（不需要返回值）。

        Returns:
            更新后的状态副本。
        """
        with self._lock:
            row = self.conn.execute(
                "SELECT payload FROM rolling_state WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if not row:
                state = RollingState(thread_id=thread_id)
            else:
                try:
                    state = RollingState.from_dict(json.loads(row[0]))
                except Exception:  # noqa: BLE001
                    state = RollingState(thread_id=thread_id)

            mutate(state)

            self.conn.execute(
                "INSERT INTO rolling_state(thread_id, payload, updated_at) "
                "VALUES (?, ?, datetime('now')) "
                "ON CONFLICT(thread_id) DO UPDATE SET "
                "payload = excluded.payload, updated_at = excluded.updated_at",
                (thread_id, json.dumps(state.to_dict(),
                                       ensure_ascii=False)),
            )
            self.conn.commit()
            return state

    def close(self) -> None:
        with self._lock:
            self.conn.close()


def _dedupe_push(items: list[dict], item: dict, limit: int) -> None:
    """加入一条记录，去掉完全相同的旧记录，并限制总量。"""
    key = json.dumps(item, sort_keys=True, ensure_ascii=False)
    items[:] = [x for x in items
                if json.dumps(x, sort_keys=True, ensure_ascii=False) != key]
    items.append(item)
    if len(items) > limit:
        del items[: len(items) - limit]


def update_from_messages(state: RollingState,
                         messages: list[Any]) -> RollingState:
    """从消息列表增量提取事件，更新状态。

    **确定性**：不调用模型，只看工具名与参数。

    处理范围：`state.cursor` 之后的新消息。这样每轮只处理增量，
    重复调用同一批消息不会重复计数。
    """
    from context_manager import message_content

    start = max(0, min(state.cursor, len(messages)))

    # 先建 tool_call_id -> (工具名, 参数) 映射，便于把结果与调用对上
    calls: dict[str, tuple[str, dict]] = {}
    for m in messages[start:]:
        for tc in (getattr(m, "tool_calls", None) or []):
            cid = tc.get("id")
            if cid:
                calls[str(cid)] = (str(tc.get("name") or ""),
                                   tc.get("args") or {})

    for m in messages[start:]:
        mtype = str(getattr(m, "type", "") or "")

        # --- 工具结果：文件修改 / 命令执行 ---
        if mtype == "tool":
            cid = str(getattr(m, "tool_call_id", "") or "")
            name, args = calls.get(cid, ("", {}))
            content = str(message_content(m) or "")

            if _is_tool_name(name, DECISION_TOOLS):
                # 优先取**调用参数**里的决策文本，而不是工具返回值。
                # 实测踩过：返回值常是「已记录」，真正的内容在参数里。
                text = (args.get("text") or args.get("decision")
                        or args.get("content") or args.get("note") or "")
                if not text.strip():
                    text = content
                _dedupe_push(state.decisions,
                             {"text": _truncate(text)},
                             MAX_EVENTS_PER_KIND)

            elif _is_tool_name(name, TODO_TOOLS):
                _apply_todo_payload(state, args, content)

            elif _is_tool_name(name, FILE_EDIT_TOOLS):
                path = str(args.get("path") or args.get("file")
                           or args.get("file_path") or "?")
                detail = _describe_edit(name, args, content)
                _dedupe_push(state.edits,
                             {"path": path, "action": name, "detail": detail},
                             MAX_EVENTS_PER_KIND)
                state.focus = f"正在编辑 {path}"

            elif _is_tool_name(name, COMMAND_TOOLS):
                cmd = str(args.get("command") or args.get("cmd") or name)
                failed = looks_like_error(content)
                _dedupe_push(state.commands, {
                    "command": _truncate(cmd, 120),
                    "ok": not failed,
                    "detail": (extract_error_summary(content) if failed
                               else _truncate(content, 80)),
                }, MAX_EVENTS_PER_KIND)
                if failed:
                    state.last_error = extract_error_summary(content)
                    state.focus = f"修复命令失败：{_truncate(cmd, 60)}"
                elif state.last_error:
                    # 命令成功且此前有报错 => 错误已解决
                    state.last_error = ""
                    state.focus = f"验证通过：{_truncate(cmd, 60)}"

        # --- 待办工具也可能直接出现在 tool_calls 里（无结果）---
        elif mtype in ("ai", "assistant"):
            for tc in (getattr(m, "tool_calls", None) or []):
                name = str(tc.get("name") or "")
                if _is_tool_name(name, TODO_TOOLS):
                    _apply_todo_payload(state, tc.get("args") or {}, "")

    # --- cursor 不能无条件推进 ---
    #
    # 实测踩过：`after_model` 在「工具调用已发出、结果还没回来」时就触发一次，
    # 此时最后一条是带 tool_calls 的 AI 消息。如果这时把 cursor 推到末尾，
    # 下一轮（工具结果已到）就会从 cursor 之后开始，**跳过那条工具结果**，
    # 决策/文件修改全部丢失。
    #
    # 所以：只有当末尾没有「等待结果」的工具调用时，才推进 cursor。
    pending_ids = {
        str(tc.get("id"))
        for m in messages
        for tc in (getattr(m, "tool_calls", None) or [])
        if tc.get("id")
    }
    answered_ids = {
        str(getattr(m, "tool_call_id"))
        for m in messages
        if getattr(m, "tool_call_id", None)
    }
    has_pending = bool(pending_ids - answered_ids)

    if not has_pending:
        state.cursor = len(messages)
    return state


def _describe_edit(name: str, args: dict, result: str) -> str:
    """生成一句变更摘要（确定性，不调模型）。"""
    old = args.get("old") or args.get("old_string") or args.get("search")
    new = args.get("new") or args.get("new_string") or args.get("replace")
    if old and new:
        return (f"把 {_truncate(old, 40)!r} 改成 {_truncate(new, 40)!r}")
    if new:
        return f"写入 {_truncate(new, 50)!r}"
    if result:
        return _truncate(result, 80)
    return name


def _apply_todo_payload(state: RollingState, args: dict, result: str) -> None:
    """把 todo 工具的输入转成状态里的待办。"""
    todos = args.get("todos") or args.get("items")
    if isinstance(todos, list):
        normalized: list[dict] = []
        for t in todos:
            if isinstance(t, dict):
                text = str(t.get("content") or t.get("text") or "")
                status = str(t.get("status") or "")
                done = status in ("completed", "done", "已完成")
                if text:
                    normalized.append({"text": _truncate(text, 120),
                                       "done": done})
            elif isinstance(t, str) and t.strip():
                normalized.append({"text": _truncate(t, 120), "done": False})
        if normalized:
            state.todos = normalized[:MAX_EVENTS_PER_KIND]
            current = [t for t in state.todos if not t["done"]]
            if current:
                state.focus = current[0]["text"]
            return

    # 单个待办（如 todo_write(content="...", status="...")）
    text = str(args.get("content") or args.get("text") or "")
    if text:
        status = str(args.get("status") or "")
        done = status in ("completed", "done", "已完成")
        for t in state.todos:
            if t["text"] == _truncate(text, 120):
                t["done"] = done
                break
        else:
            state.todos.append({"text": _truncate(text, 120), "done": done})
            if len(state.todos) > MAX_EVENTS_PER_KIND:
                del state.todos[: len(state.todos) - MAX_EVENTS_PER_KIND]
        if not done:
            state.focus = _truncate(text, 120)
    elif result:
        state.focus = _truncate(result, 120)
