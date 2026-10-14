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

# 召回阈值（见 ContextManager._is_related）
# MATCH_RATIO：提问与记忆的匹配单元重合度下限。
#   实测正例通过值均为 1.00，反例最高 0.20，取 0.5 留足两侧余量。
MATCH_RATIO = 0.5
# MIN_QUERY_UNITS：提问至少要有几个匹配单元才启用比例判定。
#   防止 "缓存" 这类极短提问分母为 1、命中即 100% 而误召回无关记忆。
MIN_QUERY_UNITS = 3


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

    @staticmethod
    def match_units(text: str) -> set[str]:
        """查询侧匹配单元：中文→二元组，拉丁/数字→整词。

        与 tokenize 的区别：**不保留整串中文**。
        tokenize 会把 "循环依赖是什么原因" 整句留成一个 9 字 token，
        而记忆侧对应的是 "循环依赖"（4 字），两者永远对不上；
        真正能重叠的只有二元组，所以这里只取二元组，避免污染分母。
        """
        text = (text or "").lower()
        units: set[str] = set()
        for part in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
            if re.fullmatch(r"[\u4e00-\u9fff]+", part):
                for i in range(len(part) - 1):
                    bi = part[i : i + 2]
                    if bi not in STOP_TOKENS:
                        units.add(bi)
            elif len(part) >= 2 and part not in STOP_TOKENS:
                units.add(part)
        return units

    @staticmethod
    def memory_terms(text: str) -> set[str]:
        """记忆侧「词」：按分隔符和中英边界切开，保留长度 >= 2 的片段。

        例："spring_循环依赖" → {"spring", "循环依赖"}
        用于判断「记忆里的词是否原样出现在用户提问里」。
        """
        terms: set[str] = set()
        for chunk in re.split(r"[^a-z0-9\u4e00-\u9fff]+", (text or "").lower()):
            if not chunk:
                continue
            for piece in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", chunk):
                if len(piece) >= 2 and piece not in STOP_TOKENS:
                    terms.add(piece)
        return terms

    def _is_related(self, query: str, key: str, value: str) -> bool:
        """判断一条 project/knowledge 记忆是否与本次提问相关。

        三条信号，任一成立即算相关：

        1. **原样命中**：记忆里的某个词直接出现在提问里。
           最强信号，且对中文天然有效（"循环依赖" in "循环依赖是什么原因"）。
        2. **片段命中**：提问本身就是 key 里某个词的一部分（用户只打了半截，
           如 "循环依"、"缓存穿"）。要求提问长度 >= 2，避免单字乱命中。
        3. **重叠比例**：提问与记忆的匹配单元重合度 >= MATCH_RATIO。
           要求提问至少有 MIN_QUERY_UNITS 个单元——否则像 "缓存" 这种
           极短提问，分母只有 1，命中 1 个就是 100%，会误召回。

        背景：原先只靠「重叠 token 长度 >= 3」，而中文二元组长度恒为 2，
        导致纯中文 key 几乎永远召不回（见 ARCHITECTURE.md 11.1）。
        """
        q = (query or "").lower()
        if not q:
            return False

        # 信号 1：记忆词原样出现在提问里
        if any(t in q for t in self.memory_terms(key) | self.memory_terms(value)):
            return True

        # 信号 2：提问是 key 词的片段（至少 2 字）
        if len(q) >= 2 and any(
            len(t) >= 2 and q in t for t in self.memory_terms(key)
        ):
            return True

        # 信号 3：重叠比例
        query_units = self.match_units(query)
        if len(query_units) < MIN_QUERY_UNITS:
            return False
        overlap = query_units & self.match_units(f"{key} {value}")
        return len(overlap) / len(query_units) >= MATCH_RATIO

    def recall(
        self,
        user_id: str,
        query: str,
        store: Any,
    ) -> list[dict]:
        """profile/preference 基线 + project/knowledge 关键词命中。"""
        memories = store.get(user_id)
        baseline: list[dict] = []
        related: list[dict] = []

        for item in memories:
            category = item["category"]
            if category in ("profile", "preference"):
                baseline.append(item)
                continue
            if category in ("project", "knowledge"):
                if self._is_related(query, item["key"], item["value"]):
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
