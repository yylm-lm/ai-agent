"""父子块结构 + 命中高亮。

设计
----
**父子块（Parent-Child）**
    父块 = 一整轮问答（完整上下文）
    子块 = 父块里的一个「语义块」（精准检索单元）

    检索：用子块算相似度 → 精准
    返回：按 parent_id 取回父块 → 完整
    高亮：标出命中的子块 → 告诉模型重点在哪

为什么子块不能是「一句话」
--------------------------
实测一条 1501 字符的技术回答按句切分得到 36 块，其中 28% 是低价值块：
    ## 3. 定位对象                 ← 标题，单独检索无意义
    RSS 涨不等于老年代涨，先排除：   ← 引导句，信息不完整
    FGC 耗时。                     ← 碎片，依附于上一条命令
标题与它的内容、引导句与它的列表项，本来就是**一个语义整体**。

所以切分单元是 **Markdown 结构块**，而不是句子。

四条切分规则
------------
1. **结构优先**：按标题、代码块、表格切分
2. **超长降级**：单个结构块超过 MAX_CHILD_TOKENS 时，在块内按空行分段
3. **语境前缀**：超长降级切出的子块，头部拼上所属标题
   （`【上下文：3. 定位对象】`），避免脱离标题后丢失语义
4. **特殊保护**：含反引号的代码/命令行整块保留，严禁切断

为什么需要语境前缀
------------------
同一个标题下切成多块后，第 2 块可能只写「- 线程数暴涨（线程栈）」，
脱离标题就不知道在讲什么。前缀把标题带回去。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---- 结构识别 ----
# 标题行：## xxx
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
# 代码围栏
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
# 表格行
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
# 含反引号的行内代码（不可切断的内容）
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# 子块最短长度（字）。太短没有检索价值。
MIN_CHILD_LEN = 4

# 单个结构块的最大 token 数。超过则按空行在块内继续切。
# 512 是常见 embedding 模型的舒适区（bge-small-zh 上限 512 token）。
MAX_CHILD_TOKENS = 512

# 估算 token 用的字符/token 比。中文约 1.5~2 字/token，
# 这里保守取 1.5（即 512 token ≈ 768 字符），宁可早切不可超限。
CHARS_PER_TOKEN = 1.5

# 单条消息最多切多少个子块（防止长回答产生几百块）。
MAX_CHILDREN_PER_FIELD = 40

# 语境前缀模板
CONTEXT_PREFIX = "【上下文：{heading}】"


@dataclass
class Child:
    """子块：一个语义块（Markdown 结构块或降级后的段落）。"""
    text: str
    # 在父块中的字符区间，用于高亮
    start: int = 0
    end: int = 0
    # 属于父块的哪个字段："user" 或 "assistant"
    field: str = ""
    # 所属标题（用于语境前缀与调试）
    heading: str = ""
    # 是否是超长降级切出来的（降级块带语境前缀）
    degraded: bool = False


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


def estimate_tokens(text: str) -> int:
    """粗估 token 数（中文按 CHARS_PER_TOKEN 字/token）。"""
    return int(len(text or "") / CHARS_PER_TOKEN) + 1


# ---------------------------------------------------------------------------
# 结构切分
# ---------------------------------------------------------------------------
@dataclass
class _Section:
    """一个 Markdown 结构块：标题 + 其下内容。"""
    heading: str        # 最近一级标题（可能为空）
    body: str           # 块正文（含标题行本身）
    start: int          # 在原文中的起始位置
    end: int            # 结束位置


def _split_sections(text: str) -> list[_Section]:
    """按 Markdown 结构把文本切成若干 section。

    切分边界：
      - 标题行（`## xxx`）开启新 section
      - 代码块（``` ... ```）整体保留，不参与边界判断
      - 表格（连续 `|...|` 行）整体保留

    每个 section 的 heading 记录**它所属的最近一级标题**，
    用于超长降级时生成语境前缀。
    """
    if not (text or "").strip():
        return []

    # 先标记受保护区间（代码块、表格），这些区间内不识别标题
    protected: list[tuple[int, int]] = []
    for m in _FENCE_RE.finditer(text):
        protected.append((m.start(), m.end()))

    # 表格：连续多行以 | 开头
    table_start = None
    for m in re.finditer(r"(?:^\s*\|.*\|\s*$\n?){2,}", text, re.MULTILINE):
        protected.append((m.start(), m.end()))

    def is_protected(pos: int) -> bool:
        for s, e in protected:
            if s <= pos < e:
                return True
        return False

    # 找出所有标题行的位置（跳过受保护区间）
    heading_positions: list[tuple[int, int, str]] = []  # (start, end, text)
    pos = 0
    for line in text.splitlines(keepends=True):
        line_start = pos
        pos += len(line)
        m = _HEADING_RE.match(line.rstrip("\n"))
        if m and not is_protected(line_start):
            heading_positions.append((line_start, pos, line.strip()))

    if not heading_positions:
        # 没有标题：整段作为一个 section
        return [_Section(heading="", body=text, start=0, end=len(text))]

    sections: list[_Section] = []
    # 第一个标题之前的内容
    if heading_positions[0][0] > 0:
        head = text[:heading_positions[0][0]]
        if head.strip():
            sections.append(_Section(heading="", body=head,
                                     start=0, end=heading_positions[0][0]))

    for i, (h_start, h_end, h_text) in enumerate(heading_positions):
        next_start = (heading_positions[i + 1][0]
                      if i + 1 < len(heading_positions) else len(text))
        body = text[h_start:next_start]
        if not body.strip():
            continue
        # 去掉 # 号作为 heading 名
        name = re.sub(r"^#{1,6}\s*", "", h_text).strip()
        sections.append(_Section(heading=name, body=body,
                                 start=h_start, end=next_start))

    return sections


def _split_by_blank_lines(body: str, start: int) -> list[tuple[str, int, int]]:
    """按空行把 body 切成段落，返回 [(text, start, end)]。"""
    out: list[tuple[str, int, int]] = []
    offset = 0
    for chunk in re.split(r"(\n\s*\n)", body):
        if chunk and not re.fullmatch(r"\n\s*\n", chunk):
            if chunk.strip():
                out.append((chunk, start + offset, start + offset + len(chunk)))
        offset += len(chunk)
    return out


def _is_protected_content(text: str) -> bool:
    """判断这段内容是否必须整块保留（含反引号代码 / 命令行 / 代码围栏）。"""
    if "```" in text:
        return True
    if _INLINE_CODE_RE.search(text):
        return True
    return False


def _pack_paragraphs(paras: list[tuple[str, int, int]],
                     max_tokens: int) -> list[list[tuple[str, int, int]]]:
    """把段落打包成若干组，每组不超过 max_tokens。

    含反引号的段落单独成组，避免与前后文混在一起后被截断。
    """
    groups: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    current_tokens = 0

    for para in paras:
        text = para[0]
        t = estimate_tokens(text)
        # 受保护内容（代码）单独成组
        if _is_protected_content(text):
            if current:
                groups.append(current)
                current, current_tokens = [], 0
            groups.append([para])
            continue
        if current and current_tokens + t > max_tokens:
            groups.append(current)
            current, current_tokens = [], 0
        current.append(para)
        current_tokens += t

    if current:
        groups.append(current)
    return groups


def split_children(text: str, field_name: str = "assistant") -> list[Child]:
    """把一段文本切成子块（语义块）。

    规则见模块 docstring 的四条。
    """
    if not (text or "").strip():
        return []

    children: list[Child] = []
    for sec in _split_sections(text):
        body = sec.body
        heading = sec.heading

        # 未超长：整个 section 作为一块
        if estimate_tokens(body) <= MAX_CHILD_TOKENS:
            stripped = body.strip()
            if len(stripped) >= MIN_CHILD_LEN:
                lead = len(body) - len(body.lstrip())
                children.append(Child(
                    text=stripped,
                    start=sec.start + lead,
                    end=sec.start + lead + len(stripped),
                    field=field_name,
                    heading=heading,
                ))
            continue

        # 超长：块内按空行分段，再打包到 <= MAX_CHILD_TOKENS
        paras = _split_by_blank_lines(body, sec.start)
        for group in _pack_paragraphs(paras, MAX_CHILD_TOKENS):
            if not group:
                continue
            g_start = group[0][1]
            g_end = group[-1][2]
            raw = text[g_start:g_end]
            stripped = raw.strip()
            if len(stripped) < MIN_CHILD_LEN:
                continue
            lead = len(raw) - len(raw.lstrip())
            # **语境前缀**：把所属标题拼到块头，避免脱离标题后丢失语义。
            # 若该块本身已包含标题行（第一段通常是），就不再重复加前缀。
            body_text = stripped
            if heading and not stripped.lstrip().startswith("#"):
                body_text = f"{CONTEXT_PREFIX.format(heading=heading)}\n{stripped}"
            children.append(Child(
                text=body_text,
                start=g_start + lead,
                end=g_start + lead + len(stripped),
                field=field_name,
                heading=heading,
                degraded=True,
            ))

    # 兜底：没切出任何块（如无标点的极短文本）
    if not children:
        t = text.strip()
        if t:
            lead = len(text) - len(text.lstrip())
            children.append(Child(text=t, start=lead, end=lead + len(t),
                                  field=field_name))

    children.sort(key=lambda c: c.start)

    # 数量超限时合并（不丢弃）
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
        merged.append(Child(
            text=text,
            start=group[0].start,
            end=group[-1].end,
            field=group[0].field,
            heading=group[0].heading,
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
