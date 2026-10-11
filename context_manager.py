"""Context Manager: Checkpoint 存全量，这里只决定本轮模型看见什么。"""

from __future__ import annotations

import re
from typing import Any


SYSTEM_POLICY = """
你是一个 AI 小助手。

## 该记住什么
- 要存：跨会话仍有用的稳定事实（技术栈、偏好、项目状态、可复用排障结论）。
- 更新已有记忆时填写 change_reason。
- 不存：一次性计算、天气、闲聊、本轮临时参数。

## 该看什么
- ## Related Memory 已注入本轮相关长期记忆；能据此回答就不要再调 get_memory。
- 只有需要更细的 project/knowledge，或要看历史版本时，才调用 get_memory / get_memory_history。
- 近期对话已按完整轮次裁剪，请基于当前可见上下文作答。

## 何时调工具
- 算数 → calculator；天气 → get_weather；不要编造结果。
- 用户给出新的稳定事实 → save_memory（选对 category）。
- 要回溯旧结论 → get_memory_history / restore_memory。
""".strip()

# 召回时忽略过于泛化的词，减少误匹配
STOP_TOKENS = {
    "怎么",
    "什么",
    "如何",
    "解决",
    "方案",
    "问题",
    "一个",
    "一下",
    "这个",
    "那个",
    "可以",
    "需要",
    "进行",
    "相关",
    "步骤",
    "根因",
}


def message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role") or message.get("type") or "")
    return str(getattr(message, "type", "") or "")


def message_content(message: Any) -> str:
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return str(content or "")


def is_user_message(message: Any) -> bool:
    return message_role(message) in ("human", "user")


def latest_user_query(messages: list[Any]) -> str:
    for message in reversed(list(messages)):
        if is_user_message(message):
            text = message_content(message).strip()
            if text:
                return text
    return ""


class ContextManager:
    def __init__(
        self,
        keep_turns: int = 6,
        keep_last: int | None = None,
        max_related_per_category: int = 5,
    ):
        # keep_last 仅作兼容：若传入则按「约每轮 4 条」粗算轮次
        if keep_last is not None:
            keep_turns = max(1, (keep_last + 3) // 4) if keep_last > 0 else 0
        self.keep_turns = keep_turns
        self.max_related_per_category = max_related_per_category

    def prune(
        self,
        messages: list[Any],
        keep_turns: int | None = None,
        keep_last: int | None = None,
    ) -> list[Any]:
        """按完整 user 轮次裁剪视图，不修改 Checkpoint 全量历史。

        keep_last 兼容旧调用：
        - keep_last=0 → 空列表（修复 messages[-0:] 返回全量的 bug）
        - keep_last>0 → 粗算为 keep_turns 后按轮次裁剪
        """
        if keep_last is not None:
            if keep_last < 0:
                raise ValueError("keep_last must be >= 0")
            if keep_last == 0:
                return []
            turns = max(1, (keep_last + 3) // 4)
        else:
            turns = self.keep_turns if keep_turns is None else keep_turns

        if turns < 0:
            raise ValueError("keep_turns must be >= 0")
        if turns == 0:
            return []

        user_indexes = [
            i for i, message in enumerate(messages) if is_user_message(message)
        ]
        if not user_indexes:
            # 没有 user 消息时退回条数尾窗，并正确处理 0
            n = turns * 4
            if n == 0:
                return []
            if len(messages) <= n:
                return list(messages)
            return list(messages[-n:])

        if len(user_indexes) <= turns:
            return list(messages)

        start = user_indexes[-turns]
        return list(messages[start:])

    @staticmethod
    def tokenize(text: str) -> set[str]:
        text = (text or "").lower()
        parts = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text)
        tokens: set[str] = set()
        for part in parts:
            if re.fullmatch(r"[\u4e00-\u9fff]+", part):
                if part not in STOP_TOKENS:
                    tokens.add(part)
                if len(part) >= 2:
                    for i in range(len(part) - 1):
                        bi = part[i : i + 2]
                        if bi not in STOP_TOKENS:
                            tokens.add(bi)
            elif len(part) >= 2 and part not in STOP_TOKENS:
                tokens.add(part)
        return tokens

    def recall(
        self,
        user_id: str,
        query: str,
        store: Any,
    ) -> list[dict]:
        """profile/preference 基线 + project/knowledge 关键词命中。"""
        memories = store.get(user_id)
        query_tokens = self.tokenize(query)
        baseline: list[dict] = []
        related: list[dict] = []

        for item in memories:
            category = item["category"]
            if category in ("profile", "preference"):
                baseline.append(item)
                continue
            if category in ("project", "knowledge"):
                blob = f"{item['key']} {item['value']}"
                overlap = query_tokens & self.tokenize(blob)
                key_hit = item["key"].lower() in (query or "").lower() or any(
                    t in item["key"].lower() for t in query_tokens if len(t) >= 3
                )
                if key_hit or any(len(t) >= 3 for t in overlap):
                    related.append(item)

        capped: list[dict] = []
        counts: dict[str, int] = {}
        for item in related:
            category = item["category"]
            counts[category] = counts.get(category, 0) + 1
            if counts[category] <= self.max_related_per_category:
                capped.append(item)

        return baseline + capped

    def assemble(
        self,
        system_policy: str,
        memories: list[dict],
        query: str,
    ) -> str:
        """组装 system：策略 + 当前任务 + 相关记忆。"""
        lines = [
            system_policy.strip(),
            "",
            "## Current Task",
            (query or "").strip() or "(empty)",
            "",
            "## Related Memory",
        ]
        if not memories:
            lines.append("(none)")
        else:
            for item in memories:
                lines.append(
                    f"- [{item['category']}] {item['key']} = {item['value']}"
                )
        return "\n".join(lines)

    def prepare(
        self,
        messages: list[Any],
        user_id: str,
        store: Any,
        system_policy: str = SYSTEM_POLICY,
    ) -> dict[str, Any]:
        """一次完成：裁剪视图 + 召回 + 组装（供模型调用前使用）。"""
        query = latest_user_query(messages)
        recent = self.prune(messages)
        memories = self.recall(user_id, query, store)
        system = self.assemble(system_policy, memories, query)
        return {
            "messages": recent,
            "system": system,
            "query": query,
            "memories": memories,
        }
