"""混合检索：BM25（关键词）+ 向量（语义）+ RRF 融合 + 低置信拒答。

设计依据（来自需求）
--------------------
1. **多路互补**：BM25 与向量并行，用 RRF 按**排名**融合，
   避免单一检索的盲区。RRF 不需要两路分数可比 —— 这正是它的价值，
   BM25 分数与余弦距离本来就不是一个量纲。

2. **低置信拒答**：RRF 得分过低 / 结果缺乏共识时，明确说"信息不足"，
   而不是硬答。

3. **冲突过滤**：分意图冲突与事实冲突两层。
   - 意图冲突：多路结果指向不同主题 → 不合并，提示澄清
   - 事实冲突：召回内容互相矛盾 → 原文都呈上，让模型显式指出矛盾

实现取舍
--------
冲突判定用**启发式**（数字不一致、一正一负），不做 LLM 判定 ——
后者每次检索多一次模型调用，成本过高。语义级矛盾留给模型在答案里处理，
我们只负责把矛盾的原文都交给它。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

# RRF 常数。论文默认 60，作用是压低头部排名的权重差，
# 让多路结果都能贡献，而不是被第一名独吞。
RRF_K = 60

# 低置信拒答阈值。
#
# **为什么不用 RRF 分数**（实测教训）：
# RRF 归一化分在单路排第 1 时是 1/(60+1)=0.0164，排第 2 是 0.0161，
# 相邻排名只差 0.000264。用绝对阈值切分，要么永远触发不了，
# 要么把正常结果全拒掉。根本原因是 **RRF 分数只反映排名，不反映相关程度**：
# 排第 1 就是排第 1，不管它的向量距离是 0.42 还是 1.05。
# 所以「分数低」这件事在 RRF 里根本不存在。
#
# **改用 Cross-Encoder 的分数**：它直接对 (查询, 文档) 打分，
# 输出的是真实相关度（logit），可以跨查询比较，也能定绝对阈值。
# 实测分布（bge-reranker-base，中文）：
#     强相关  2.8 ~ 5.6
#     弱相关 -2.4 ~ -1.3
#     无关   -10 以下
#
# 阈值取 -1.5（实测扫描的最优点）：
#     阈值    正例保留   模糊保留   弱相关拒答
#     -2.5    6/7       2/2        1/1
#     -1.5    6/7       2/2        1/1     ← 这里
#     -1.0    6/7       1/2        1/1     （开始误伤模糊查询）
#      0.0    5/7       1/2        1/1     （误伤更多正例）
#
# **已知局限**：reranker 在中文技术短句上不稳定。实测
# 「堆溢出怎么排查」→「堆内存和 GC 日志」只得 -2.39（正确答案却被判低分），
# 而「记录一下」得 -1.34（更该被拒的反而分更高）。
# 这不是阈值能解决的，是模型能力边界。若后续换更强的 reranker，需重新标定。
MIN_RERANK_SCORE = -1.5
# 需要重排的候选数。reranker 是 O(n) 次前向，不宜给太大。
RERANK_TOP_N = 10

# 结果之间「共识」判定：至少这么多条来自不同路，才算有多路支持
MIN_PATHS_AGREE = 1

# 冲突检测：数字与否定词
#
# 数字要连单位一起取，否则 "1/4"（比例）和 "1GB"（绝对值）会被当成
# 「数字不一致」而误报冲突 —— 它们根本不是同一个量纲。
_NUMBER_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:gb|mb|kb|tb|g|m|k|%|ms|s|个|条|次|秒|分钟|小时|天)?",
    re.IGNORECASE,
)
# 比例形式单独识别，不与绝对值混比
_RATIO_RE = re.compile(r"\d+\s*/\s*\d+")
_NEGATIONS = ("不", "没", "无", "非", "禁止", "避免", "不要", "不能")


@dataclass
class Hit:
    """一条检索结果。"""
    message_id: str
    content: str
    role: str = ""
    # 各路原始信息
    bm25_rank: int | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    vector_distance: float | None = None
    # 融合后
    rrf_score: float = 0.0
    rrf_normalized: float = 0.0
    paths: list[str] = field(default_factory=list)
    # 重排后（Cross-Encoder 打分，真实相关度，可跨查询比较）
    rerank_score: float | None = None
    rerank_rank: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "content": self.content,
            "role": self.role,
            "rrf_score": round(self.rrf_score, 6),
            "rrf_normalized": round(self.rrf_normalized, 6),
            "rerank_score": (round(self.rerank_score, 4)
                             if self.rerank_score is not None else None),
            "paths": list(self.paths),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "vector_distance": self.vector_distance,
        }


@dataclass
class RetrievalResult:
    """一次检索的完整结果，含拒答/冲突信息。"""
    hits: list[Hit]
    refused: bool = False
    reason: str = ""
    # 事实冲突：成对的矛盾原文
    conflicts: list[tuple[Hit, Hit, str]] = field(default_factory=list)
    # 意图冲突：多路结果主题不一致
    intent_conflict: bool = False
    intent_detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": [h.as_dict() for h in self.hits],
            "refused": self.refused,
            "reason": self.reason,
            "conflicts": [
                {"a": a.content, "b": b.content, "why": why}
                for a, b, why in self.conflicts
            ],
            "intent_conflict": self.intent_conflict,
            "intent_detail": self.intent_detail,
        }


# ---------------------------------------------------------------------------
# BM25（自实现，避免引入依赖）
# ---------------------------------------------------------------------------
class BM25:
    """极简 BM25 实现。中文用二元组切分，与项目现有 match_units 一致。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = []
        self.doc_ids: list[str] = []
        self.df: dict[str, int] = {}
        self.avgdl: float = 0.0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        from context_manager import STOP_TOKENS

        # 用二元组 + 拉丁词，保留重复（BM25 需要词频）。
        # **必须过滤停用词**：否则「今天天气怎么样」里的「怎么」
        # 会与「循环依赖怎么解决」匹配上，让无关查询也拿到高分。
        text = (text or "").lower()
        out: list[str] = []
        for part in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
            if re.fullmatch(r"[\u4e00-\u9fff]+", part):
                if len(part) == 1:
                    if part not in STOP_TOKENS:
                        out.append(part)
                for i in range(len(part) - 1):
                    bi = part[i:i + 2]
                    if bi not in STOP_TOKENS:
                        out.append(bi)
            elif len(part) >= 2 and part not in STOP_TOKENS:
                out.append(part)
        return out

    def add(self, doc_id: str, text: str) -> None:
        toks = self.tokenize(text)
        self.docs.append(toks)
        self.doc_ids.append(doc_id)
        for t in set(toks):
            self.df[t] = self.df.get(t, 0) + 1

    def finalize(self) -> None:
        n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / n) if n else 0.0

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        n = len(self.docs)
        if n == 0:
            return []
        q_toks = self.tokenize(query)
        if not q_toks:
            return []
        scores: dict[int, float] = {}
        for t in q_toks:
            df = self.df.get(t, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, doc in enumerate(self.docs):
                tf = doc.count(t)
                if tf == 0:
                    continue
                dl = len(doc)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[i] = scores.get(i, 0.0) + idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [(self.doc_ids[i], s) for i, s in ranked]


# ---------------------------------------------------------------------------
# 融合与过滤
# ---------------------------------------------------------------------------
def rrf_fuse(
    bm25_hits: list[tuple[str, float]],
    vector_hits: list[tuple[str, float]],
    k: int = RRF_K,
) -> list[Hit]:
    """用 RRF 融合两路结果。

    RRF 只看排名，不看原始分数 —— 这样 BM25 分数（可能上千）
    和向量距离（0~2）不必可比，避免归一化带来的偏差。

    同时计算 `rrf_normalized`（原始分 / 参与路数），
    使「只有一路可用」时仍能与双路结果比较。
    """
    table: dict[str, Hit] = {}
    active_paths = 0
    if bm25_hits:
        active_paths += 1
    if vector_hits:
        active_paths += 1
    active_paths = max(active_paths, 1)

    for rank, (mid, score) in enumerate(bm25_hits, start=1):
        h = table.get(mid)
        if h is None:
            h = Hit(message_id=mid, content="", role="")
            table[mid] = h
        h.bm25_rank = rank
        h.bm25_score = score
        h.rrf_score += 1.0 / (k + rank)
        if "bm25" not in h.paths:
            h.paths.append("bm25")

    for rank, (mid, dist) in enumerate(vector_hits, start=1):
        h = table.get(mid)
        if h is None:
            h = Hit(message_id=mid, content="", role="")
            table[mid] = h
        h.vector_rank = rank
        h.vector_distance = dist
        h.rrf_score += 1.0 / (k + rank)
        if "vector" not in h.paths:
            h.paths.append("vector")

    for h in table.values():
        h.rrf_normalized = h.rrf_score / active_paths

    return sorted(table.values(), key=lambda h: -h.rrf_score)


def _extract_numbers(text: str) -> set[str]:
    """提取带单位的数值，并剔除比例表达式（1/4 之类）。

    比例与绝对值不是同一量纲，混比会误报冲突。
    """
    ratios = {r.replace(" ", "") for r in _RATIO_RE.findall(text)}
    cleaned = _RATIO_RE.sub(" ", text)
    nums = {n.strip().lower().replace(" ", "") for n in _NUMBER_RE.findall(cleaned)}
    # 去掉被比例覆盖的裸数字
    if ratios:
        covered = set()
        for r in ratios:
            covered.update(re.findall(r"\d+", r))
        nums = {n for n in nums if not (n.isdigit() and n in covered)}
    return nums


def _topic_similar(
    a: str,
    b: str,
    embed: Any = None,
    max_distance: float = 1.0,
) -> bool:
    """判断两段文本是否在讲同一件事。

    优先用向量距离（语义可靠）；没有 embedding 时退回字面 Jaccard。
    字面 Jaccard 对「同义不同说法」太脆弱（实测同一主题可低至 0.12），
    所以只在没有向量能力时作为兜底。
    """
    if embed is not None:
        try:
            va, vb = embed([a]), embed([b])
            va, vb = va[0], vb[0]
            import numpy as np

            va, vb = np.asarray(va), np.asarray(vb)
            dist = float(1.0 - (va @ vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
            return dist <= max_distance
        except Exception:
            pass
    return _similar(a, b, threshold=0.15)


def _is_question(text: str) -> bool:
    """判断是否为问句。

    问句本身没有事实主张，不能参与「一正一负」的冲突判定 ——
    "默认堆大小是多少" 与 "不对吧，应该是 1GB" 不是矛盾，
    后者只是在回答前者。
    """
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(("?", "？")):
        return True
    return any(w in t for w in ("多少", "是什么", "怎么", "如何", "为什么", "哪些", "哪个"))


def detect_fact_conflicts(
    hits: list[Hit],
    embed: Any = None,
) -> list[tuple[Hit, Hit, str]]:
    """启发式检测事实冲突。

    只抓两类**明确**的矛盾，避免误报：
      - 同量纲数字不一致（"默认堆 1GB" vs "默认堆 4GB"）
      - 一正一负（"需要三级缓存" vs "不需要三级缓存"）

    判「是否同一主题」优先用向量距离（`embed` 提供时），
    否则退回字面相似度。语义级矛盾仍交给模型在答案里指出。
    """
    conflicts: list[tuple[Hit, Hit, str]] = []
    for i in range(len(hits)):
        for j in range(i + 1, len(hits)):
            a, b = hits[i], hits[j]
            ta, tb = a.content, b.content

            # 问句没有事实主张，不参与冲突判定
            if _is_question(ta) or _is_question(tb):
                continue

            if not _topic_similar(ta, tb, embed):
                continue

            nums_a = _extract_numbers(ta)
            nums_b = _extract_numbers(tb)
            # 只比「单位相同」的数值：1GB vs 4GB 是冲突，1/4 vs 1GB 不是
            units_a = {_unit_of(n) for n in nums_a}
            units_b = {_unit_of(n) for n in nums_b}
            if nums_a and nums_b and nums_a != nums_b and (units_a & units_b):
                conflicts.append(
                    (a, b, f"数字不一致: {sorted(nums_a)} vs {sorted(nums_b)}"))
                continue

            neg_a = any(w in ta for w in _NEGATIONS)
            neg_b = any(w in tb for w in _NEGATIONS)
            if neg_a != neg_b:
                conflicts.append((a, b, "一方否定、一方肯定"))
    return conflicts


def _unit_of(num: str) -> str:
    """取数值的单位部分（'1gb' -> 'gb'，'4' -> ''）。"""
    m = re.match(r"^\d+(?:\.\d+)?\s*(.*)$", num)
    return (m.group(1).strip() if m else "").lower()


def _strip_neg(text: str) -> str:
    for w in _NEGATIONS:
        text = text.replace(w, "")
    return text


def _similar(a: str, b: str, threshold: float = 0.6) -> bool:
    """粗粒度相似度：二元组 Jaccard。"""
    from context_manager import ContextManager

    ua, ub = ContextManager.match_units(a), ContextManager.match_units(b)
    if not ua or not ub:
        return False
    return len(ua & ub) / len(ua | ub) >= threshold


def detect_intent_conflict(hits: list[Hit]) -> tuple[bool, str]:
    """检测意图冲突：多路结果是否指向不同主题。

    做法：把结果按来源路分组，若「只有 BM25 支持」和「只有向量支持」
    的头部结果彼此不相似，说明两路各说各话。
    """
    if len(hits) < 2:
        return False, ""

    only_bm25 = [h for h in hits if h.paths == ["bm25"]]
    only_vec = [h for h in hits if h.paths == ["vector"]]
    if not only_bm25 or not only_vec:
        return False, ""

    a, b = only_bm25[0], only_vec[0]
    if _similar(a.content, b.content, threshold=0.25):
        return False, ""
    return True, (
        f"关键词检索指向「{a.content[:24]}」，"
        f"语义检索指向「{b.content[:24]}」，两者主题不同"
    )


def rerank_hits(
    query: str,
    hits: list[Hit],
    reranker: Any,
    top_n: int = RERANK_TOP_N,
) -> list[Hit]:
    """用 Cross-Encoder 对候选重新打分并排序。

    为什么需要重排
    --------------
    RRF 只融合「排名」，丢失了相关程度：排第 1 就是排第 1，
    不管它到底有多相关。Cross-Encoder 直接对 (query, doc) 打分，
    输出的 logit 是**真实相关度**，既能改善排序，也能定绝对阈值
    用于低置信拒答。

    为什么只对 top_n 重排
    ---------------------
    Cross-Encoder 要把 query 和每个 doc 拼起来跑一次前向，
    成本随候选数线性增长。只对头部候选重排，性价比最高。

    失败时（reranker 不可用）原样返回，不阻断检索。
    """
    if not hits or reranker is None:
        return hits

    head = hits[:top_n]
    tail = hits[top_n:]

    try:
        docs = [h.content for h in head]
        scores = list(reranker.rerank(query, docs))
    except Exception:
        return hits

    if len(scores) != len(head):
        return hits

    for h, sc in zip(head, scores):
        h.rerank_score = float(sc)

    head.sort(key=lambda h: -(h.rerank_score if h.rerank_score is not None
                              else float("-inf")))
    for i, h in enumerate(head, start=1):
        h.rerank_rank = i

    return head + tail


def should_refuse(hits: list[Hit]) -> tuple[bool, str]:
    """低置信拒答：没有任何结果，或 Cross-Encoder 分数过低。

    判据是 `Hit.rerank_score`（由 reranker 打分），不是 RRF 分数 ——
    后者只反映排名，无法表达「相关程度」，定不出有意义的阈值。
    """
    if not hits:
        return True, "没有检索到相关内容"

    scored = [h for h in hits if h.rerank_score is not None]
    if not scored:
        # 没有重排分数（reranker 不可用）：不因分数拒答，
        # 交给共识判定兜底，避免误杀。
        return False, ""

    top = max(h.rerank_score for h in scored)
    if top < MIN_RERANK_SCORE:
        return True, (
            f"检索结果置信度过低（最高重排分数 {top:.2f} < 阈值 "
            f"{MIN_RERANK_SCORE:.2f}），信息不足，无法可靠回答"
        )
    return False, ""


# 共识判定：头部结果之间是否互相支持。
#
# 为什么需要它：实测发现**单靠 RRF 分数无法区分**——
# 正例（"堆溢出怎么排查"→"堆内存和 GC 日志"）与弱相关
# （"优化一下性能"）的归一化分都是 0.0164，完全重叠。
# 但正例的特征是「多个头部结果指向同一主题」，弱相关则是
# 「几个互不相干的结果凑在一起」。所以要看**共识**，不只看分数。
CONSENSUS_TOP_N = 3
CONSENSUS_MIN_SUPPORT = 2
# 判「同一主题」的向量距离上限。比检索阈值(0.96)更严：
# 这里问的是「两条结果是否讲同一件事」，要求比「相关」更高。
CONSENSUS_MAX_DISTANCE = 0.85


def measure_consensus(
    hits: list[Hit],
    embed: Any = None,
    top_n: int = CONSENSUS_TOP_N,
    max_distance: float = CONSENSUS_MAX_DISTANCE,
) -> tuple[int, list[int]]:
    """衡量头部结果之间的共识：有几个结果与第一名讲同一件事。

    返回 (支持数, 支持者索引列表)。
    """
    if not hits:
        return 0, []
    head = hits[:top_n]
    if len(head) == 1:
        return 1, [0]

    supporters = [0]
    for i in range(1, len(head)):
        if _topic_similar(head[0].content, head[i].content, embed,
                          max_distance=max_distance):
            supporters.append(i)
    return len(supporters), supporters


def should_refuse_by_consensus(
    hits: list[Hit],
    embed: Any = None,
) -> tuple[bool, str]:
    """基于共识的拒答：头部结果之间缺乏共识时拒答。

    这是对 `should_refuse`（纯分数）的补充。分数够但结果各说各话，
    说明检索没有真正命中主题。
    """
    if not hits:
        return True, "没有检索到相关内容"

    support, _ = measure_consensus(hits, embed)
    if support < CONSENSUS_MIN_SUPPORT:
        return True, (
            f"检索结果缺乏共识：前 {min(len(hits), CONSENSUS_TOP_N)} 条中"
            f"只有 {support} 条指向同一主题（需要 {CONSENSUS_MIN_SUPPORT} 条），"
            f"信息不足"
        )
    return False, ""
