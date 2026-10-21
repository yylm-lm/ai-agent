"""父子块结构 + 命中高亮。

设计
----
**父子块（Parent-Child）**
    父块 = 一整轮问答（完整上下文）
    子块 = 父块里的一句话（精准检索单元）

    检索：用子块算相似度 → 精准
    返回：按 parent_id 取回父块 → 完整
    高亮：标出命中的那句话 → 告诉模型重点在哪

为什么这样最好
--------------
单条消息做检索单元有两个问题（实测）：
  1. 答案常常是「半个答案」（"堆内存和 GC 日志"），reranker 给 -7.20
  2. 整轮太长会稀释相似度

父子块把这两者拆开：**检索用细粒度，返回用粗粒度**。

句子切分的边界处理
------------------
实测发现两个坑：
  1. 代码块被切碎 → 检测 ``` 围栏，整块保留
  2. 无标点长文本无法切分 → 超过阈值时按逗号/顿号再切，仍不行则整条作子块
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# 句子切分：按句末标点。注意保留标点，便于高亮时定位。
_SENTENCE_RE = re.compile(r"[^。！？；!?;\n]+[。！？；!?;]?")
# 代码围栏
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)

# 子块最短长度（字）。太短没有检索价值。
MIN_CHILD_LEN = 4
# 子块最长长度。超过则按逗号再切。
MAX_CHILD_LEN = 160

# 单条消息最多切多少个子块。
#
# 为什么需要上限：一条 800 字符的回答能切出 46 块，长回答（含代码）
# 可达 200+ 块。每块都要跑一次 embedding，索引会非常慢。
# 实测：3 轮真实对话产生了 165 个子块。
#
# 超过上限时**合并相邻短块**，而不是直接丢弃 —— 丢弃会丢信息。
MAX_CHILDREN_PER_FIELD = 40


@dataclass
class Child:
    """子块：一句话（或代码块）。"""
    text: str
    # 在父块中的字符区间，用于高亮
    start: int = 0
    end: int = 0
    # 属于父块的哪个字段："user" 或 "assistant"
    field: str = ""


@dataclass
class Turn:
    """父块：一整轮问答。"""
    turn_index: int
    user_content: str
    assistant_content: str
    children: list[Child] = field(default_factory=list)

    @property
    def search_text(self) -> str:
        """建索引用：问题 + 回答拼接。"""
        parts = [self.user_content.strip()]
        if self.assistant_content.strip():
            parts.append(self.assistant_content.strip())
        return "\n".join(p for p in parts if p)

    def render(self, highlight_spans: list[tuple[str, int, int]] | None = None) -> str:
        """渲染成给模型看的文本，可选高亮。

        highlight_spans: [(field, start, end)]，field 为 "user"/"assistant"。
        """
        spans = highlight_spans or []
        user_spans = [(s, e) for f, s, e in spans if f == "user"]
        asst_spans = [(s, e) for f, s, e in spans if f == "assistant"]

        out = [f"【用户】{_highlight(self.user_content, user_spans)}"]
        if self.assistant_content.strip():
            out.append(f"【助手】{_highlight(self.assistant_content, asst_spans)}")
        return "\n".join(out)


def _highlight(text: str, spans: list[tuple[int, int]],
               marker: str = "【重点】") -> str:
    """在指定区间前后插入标记。

    注意：从后往前插入，避免前面的插入影响后面的下标。
    """
    if not spans:
        return text
    # 合并重叠区间并排序
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    result = text
    for s, e in reversed(merged):
        s = max(0, min(s, len(result)))
        e = max(s, min(e, len(result)))
        result = result[:s] + marker + result[s:e] + "【/重点】" + result[e:]
    return result


def split_children(text: str, field_name: str = "assistant") -> list[Child]:
    """把一段文本切成子块。

    优先按句末标点切；代码块整块保留；超长句按逗号再切。
    """
    if not (text or "").strip():
        return []

    children: list[Child] = []
    # 先抠出代码块，避免被句子切分打碎
    fences = [(m.start(), m.end()) for m in _FENCE_RE.finditer(text)]

    def in_fence(pos: int) -> tuple[int, int] | None:
        for s, e in fences:
            if s <= pos < e:
                return s, e
        return None

    # 按句子切分，但跳过代码块内部
    pos = 0
    for m in _SENTENCE_RE.finditer(text):
        s, e = m.start(), m.end()
        span = in_fence(s)
        if span:
            # 句子落在代码块里：跳过（代码块会单独处理）
            continue
        raw = text[s:e]
        stripped = raw.strip()
        if len(stripped) < MIN_CHILD_LEN:
            continue
        if len(stripped) > MAX_CHILD_LEN:
            # 超长：按逗号再切
            offset = s
            for part in re.split(r"[，,、]", raw):
                if not part.strip():
                    offset += len(part) + 1
                    continue
                if len(part.strip()) >= MIN_CHILD_LEN:
                    lead = len(part) - len(part.lstrip())
                    children.append(Child(
                        text=part.strip(),
                        start=offset + lead,
                        end=offset + lead + len(part.strip()),
                        field=field_name,
                    ))
                offset += len(part) + 1
        else:
            lead = len(raw) - len(raw.lstrip())
            children.append(Child(
                text=stripped,
                start=s + lead,
                end=s + lead + len(stripped),
                field=field_name,
            ))

    # 代码块整块作为一个子块
    for s, e in fences:
        block = text[s:e]
        if len(block.strip()) >= MIN_CHILD_LEN:
            children.append(Child(text=block.strip(), start=s, end=e,
                                  field=field_name))

    # 如果一个子块都没切出来（无标点的短文本），整条作为一个子块
    if not children:
        t = text.strip()
        if len(t) >= 1:
            lead = len(text) - len(text.lstrip())
            children.append(Child(text=t, start=lead, end=lead + len(t),
                                  field=field_name))

    # 按位置排序，便于高亮
    children.sort(key=lambda c: c.start)

    # 数量超限时合并相邻短块（不丢弃，避免丢信息）
    if len(children) > MAX_CHILDREN_PER_FIELD:
        children = _merge_to_limit(children, MAX_CHILDREN_PER_FIELD)

    return children


def _merge_to_limit(children: list[Child], limit: int) -> list[Child]:
    """把相邻子块合并到不超过 limit 个。

    做法：按目标块数均分成若干组，每组拼成一个子块，
    区间取该组首尾（这样高亮仍能覆盖整组）。
    """
    n = len(children)
    if n <= limit:
        return children

    group_size = (n + limit - 1) // limit
    merged: list[Child] = []
    for i in range(0, n, group_size):
        group = children[i:i + group_size]
        if len(group) == 1:
            merged.append(group[0])
            continue
        text = " ".join(c.text for c in group)
        # 合并后超过上限的，截断（保留前缀，仍可检索）
        if len(text) > MAX_CHILD_LEN * 2:
            text = text[:MAX_CHILD_LEN * 2]
        merged.append(Child(
            text=text,
            start=group[0].start,
            end=group[-1].end,
            field=group[0].field,
        ))
    return merged


def build_turn(turn_index: int, user_content: str,
               assistant_content: str) -> Turn:
    """由一轮问答构造父块 + 子块。"""
    turn = Turn(turn_index=turn_index,
                user_content=user_content or "",
                assistant_content=assistant_content or "")
    turn.children.extend(split_children(turn.user_content, "user"))
    turn.children.extend(split_children(turn.assistant_content, "assistant"))
    return turn
