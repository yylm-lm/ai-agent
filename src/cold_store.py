"""冷存储 + 语义检索：把对话历史存成可检索的行，按语义取回相关原文。

为什么需要它
------------
Checkpoint 里的消息是 msgpack BLOB，SQL 无法按内容查询：
    SELECT * FROM checkpoints WHERE content LIKE '%A301%'   -- 做不到

而「热窗口」一旦裁掉旧消息，那些内容对模型就永久失明了。
本模块把历史拆成可检索的行 + 向量索引，需要时按语义取回原文。

三层分工
--------
  滚动状态（下一步做）  记「结论」
  热窗口（按 token 预算） 记「细节」
  冷存储（本模块）       存「原文」，可精确取回

设计要点
--------
- **不替换 Checkpoint**：Checkpoint 仍是唯一事实来源，这里只是可检索的副本。
- **增量索引**：只索引尚未索引过的消息（按 message_id 去重）。
- **失败降级**：embedding 不可用时退回关键词检索，不让整个对话崩掉。
"""

from __future__ import annotations

import os
import sqlite3
import threading
from typing import Any

import numpy as np

# 模型缓存目录：**必须在项目内，不能放 %TEMP%**。
#
# 为什么：fastembed 默认缓存到 %TEMP%/fastembed_cache，
# 而本机的 %TEMP% 解析会落到项目目录（见 agent.md 第 29 条），
# 任何清理都可能删掉模型。
#
# 实测：embedding 约 91MB（bge-small-zh-v1.5），
# reranker 约 1077MB（默认不装）。
#
# **路径从 paths 取，不自己数层级**：本文件在 `src/`，
# `dirname(__file__)` 只到 `src/`，不是项目根 ——
# 用它会去找 `src/.models/`，模型永远加载不到。
import sys as _sys

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FASTEMBED_CACHE_DIR, HF_HOME, bootstrap as _bootstrap  # noqa: E402

_bootstrap()

DEFAULT_CACHE_DIR = FASTEMBED_CACHE_DIR

# ---------------------------------------------------------------------------
# HuggingFace 下载的环境变量（**必须在 import huggingface_hub 之前设好**）
#
# 为什么需要（实测踩过的坑）
# --------------------------
# 1. **xet 后端会往 `D:\dsh-data\huggingface\xet\logs\` 写日志**，
#    在沙箱环境下这一步被拒绝（os error 5），
#    但错误信息是 `I/O error: 拒绝访问`，完全看不出是日志目录的问题。
#    关掉 xet 后端（HF_HUB_DISABLE_XET=1）才能正常下载。
#
# 2. **huggingface_hub 默认用符号链接**存重复文件，
#    Windows 没有开发者模式时不支持，同样报 os error 5。
#    关掉（HF_HUB_DISABLE_SYMLINKS=1）走复制模式。
#
# 3. **HF_HOME 要指到项目内**，否则缓存的元数据仍落在
#    `%USERPROFILE%\.cache\huggingface` 或沙箱不可写的位置。
#
# 这些必须用 setdefault：用户显式设了就尊重用户的选择。
# ---------------------------------------------------------------------------
_HF_ENV_DEFAULTS = {
    "HF_HOME": HF_HOME,
    "HF_HUB_DISABLE_XET": "1",
    "HF_HUB_DISABLE_SYMLINKS": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
}
for _k, _v in _HF_ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)


# 相关 / 无关查询的向量距离阈值（bge-small-zh-v1.5 实测）。
#
# **按子块标定**（不是按整条消息）。子块文本更短，距离分布不同：
#   正例（目标子块）: 0.567 ~ 1.078
#   反例（无关查询最近）: 1.131 ~ 1.245
# 取 1.08：正例 7/7 全覆盖，反例 0/6 误收，两侧各留约 0.05 余量。
#
# 早期按「单条消息」标定得到 0.96，改成子块后会把正确答案
# （如「堆内存和 GC 日志」距离 1.0778）挡在候选之外 —— 实测踩过。
DEFAULT_MAX_DISTANCE = 1.08
# 单次检索最多取回几条原文
DEFAULT_TOP_K = 3

# 低置信过滤：重排分数低于此值的轮次不返回。
#
# 为什么需要它：无关查询也会带回「分数 -3.76 的勉强结果」，
# 调用方无从判断该不该用。必须在检索层就挡掉，而不是把责任推给上层。
#
# 取值依据（子块级实测）：
#     正例最低      0.98
#     模糊但相关    -1.39 ~ -0.28
#     无关查询      -3.76 及以下（「股票怎么买」为 -2.50）
# 取 -1.5：正例 7/7 全保留、模糊 2/2 全保留、无关全部挡掉。
# 早期取 -3.0 偏松，会放过「股票怎么买」这类（-2.50）。
MIN_RERANK_SCORE = -1.5

# 无重排时的低置信门槛：用**向量距离**代替 rerank 分数。
#
# 为什么必须有这个：`MIN_RERANK_SCORE` 依赖重排分数，
# 而关掉重排后所有 `score` 恒为 0.0 —— `0.0 >= -1.5` 恒真，
# 过滤**完全失效**（实测确认）。此时唯一可用的置信信号是向量距离。
#
# 与 `DEFAULT_MAX_DISTANCE` 的关系：
#   max_distance 是**准入**门槛（1.08），挡掉明显无关的；
#   这里是**取舍**门槛，收得更紧，用于减少噪音轮次。
#
# 取值依据（子块级实测，7 条正例）：
#   期望轮次的距离:      0.4245 ~ 0.9384
#   其它轮次最近的距离:  0.8361 ~ 1.1527
#
# **两者有重叠**（0.8361 < 0.9384），所以单靠距离无法完全分开 ——
# 这是嵌入模型的固有限制，不是阈值能解决的。
#
# 取 **0.96**：略高于最大期望距离（0.9384），保证不误杀正例；
# 代价是放过 0.8361~0.96 之间的部分噪音（但总比误杀好）。
# 早期取 0.95 —— 实测会误杀「堆溢出怎么排查」（0.9384 那条）。
MIN_VECTOR_CONFIDENCE = 0.96

# user 子块在重排后的降权幅度。
#
# 为什么要降权：用户的问题已经在对话历史里，检索它的价值低于检索答案。
# 实测（答案子块拼接所属问题后打分）：
#     查询「循环依赖怎么处理」
#       问题子块「Spring 循环依赖怎么解决」  = 4.93
#       答案子块「这样能解决循环依赖问题」    = 3.98
#       答案子块「用三级缓存，提前暴露…」     = 3.68
# 拼接后答案已能竞争，所以只需**温和降权**把问题压到答案之后，
# 不需要重罚（重罚会把整轮分数压到拒答线以下）。
USER_CHILD_PENALTY = 1.5

# 「查询与历史问题高度重复」时的额外降权。
#
# 另一种情况：用户问了和以前**一模一样**的问题。
# 实测：查询「JVM 调优要看什么」与历史问题逐字相同 →
#     问题子块 10.31，答案子块 7.74。
# 只靠 USER_CHILD_PENALTY=1.5 压不住（8.81 > 7.74），需要再加罚。
#
# 为什么单独设一个值而不是直接加大 USER_CHILD_PENALTY：
# 普通场景下 user 子块是合理命中（如「工位在哪」确实该命中
# 「我的工位在 A301」这句），加大通用惩罚会误伤。
DUPLICATE_QUERY_PENALTY = 4.0
# 判「高度重复」的相似度阈值（字符级 Jaccard）。
DUPLICATE_QUERY_RATIO = 0.85


def _normalize_for_dup(text: str) -> str:
    """归一化文本，用于判断「查询与历史问题是否重复」。

    去掉空白和标点，只保留实词，避免「JVM 调优要看什么」与
    「JVM调优要看什么？」被判为不同。
    """
    import re

    return re.sub(r"[^\w\u4e00-\u9fff]", "", (text or "").lower())


def _is_duplicate(a: str, b: str, threshold: float = DUPLICATE_QUERY_RATIO) -> bool:
    """判断两段归一化文本是否高度重复（字符级 Jaccard）。"""
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return False
    return len(sa & sb) / len(sa | sb) >= threshold


def _answer_head_span(assistant_text: str) -> list[tuple[str, int, int]]:
    """取答案开头的一句作为高亮区间。

    当命中的是「问题子块」时用这个：用户要的是答案，
    高亮自己的问题没有意义。
    """
    if not (assistant_text or "").strip():
        return []
    from chunking import split_children

    kids = split_children(assistant_text, "assistant")
    if not kids:
        return []
    first = kids[0]
    return [("assistant", first.start, first.end)]


# 低信息量消息不参与检索。
# 这类消息（"好的"、"嗯"、"记下了"）在语义空间里离任何查询都近，
# 会把无关查询的分数拉高，导致误召回。实测过滤后正反例间隔从 0.035 扩到 0.174。
# 注意：这里按「内容是否几乎为空/纯确认语」判断，而不是简单按长度过滤，
# 否则会误伤「用三级缓存」这类短但有信息量的回答。
LOW_INFO_PATTERNS = (
    "好的", "好", "嗯", "哦", "收到", "记下了", "知道了", "明白",
    "ok", "okay", "yes", "no", "谢谢", "感谢", "不客气",
)
# 内容长度低于该值且命中 LOW_INFO_PATTERNS 时视为低信息量
LOW_INFO_MAX_LEN = 12


def is_low_info(text: str) -> bool:
    """判断一条消息是否几乎没有检索价值。"""
    t = (text or "").strip().lower()
    if not t:
        return True
    if len(t) > LOW_INFO_MAX_LEN:
        return False
    return any(p in t for p in LOW_INFO_PATTERNS)


def _split_messages_into_turns(
    messages: list[Any],
) -> list[tuple[str, str]]:
    """把消息序列切成 [(用户问题, 助手回答), ...]。

    规则：每轮 = 一条 user + 其后到下一条 user 之前的所有消息。
    - 开头若没有 user（如系统消息后直接是 AI），单独成一轮，user 为空
    - 一轮里有多条 AI 文本时合并（用换行连接）

    **只取 AI 的文本回复，忽略工具消息**。
    实测教训：把 ToolMessage 也拼进「回答」会导致冷存储里出现
    「不支持的运算符」这类工具返回，检索时可能命中这些垃圾内容。
    工具调用链（AIMessage 无文本 + ToolMessage）属于过程，不是答案。

    已实测覆盖：标准问答 / 带工具链 / 连续助手消息 / 末轮无回答 / 开头无 user。
    """
    from context_manager import message_content, message_role

    turns: list[list[Any]] = []
    current: list[Any] | None = None

    for m in messages:
        role = message_role(m)
        if role in ("human", "user"):
            if current is not None:
                turns.append(current)
            current = [m]
        else:
            if current is None:
                current = []
            current.append(m)
    if current is not None:
        turns.append(current)

    out: list[tuple[str, str]] = []
    for group in turns:
        user_parts: list[str] = []
        asst_parts: list[str] = []
        for m in group:
            role = message_role(m)
            # 工具消息不是回答，跳过
            if role in ("tool", "function"):
                continue
            text = message_content(m).strip()
            if not text:
                continue
            if role in ("human", "user"):
                user_parts.append(text)
            elif role in ("ai", "assistant"):
                asst_parts.append(text)
            # 其他角色（system 等）忽略
        out.append(("\n".join(user_parts), "\n".join(asst_parts)))
    return out


def _load_vec_extension(conn: sqlite3.Connection) -> bool:
    """尝试加载 sqlite-vec。失败返回 False（调用方降级为关键词检索）。"""
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except Exception:
        return False


class ColdStore:
    """对话历史的可检索副本（原文 + 向量）。

    表结构
    ------
    messages       : 每条消息一行（便于关键词检索与溯源）
    vec_messages   : vec0 虚拟表，存向量，按 rowid 关联 messages.id
    """

    def __init__(
        self,
        db_path: str = "cold.db",
        model_name: str = "BAAI/bge-small-zh-v1.5",
        reranker_name: str = "BAAI/bge-reranker-base",
        max_distance: float = DEFAULT_MAX_DISTANCE,
        top_k: int = DEFAULT_TOP_K,
        enable_rerank: bool | None = None,
        min_rerank_score: float = MIN_RERANK_SCORE,
        cache_dir: str | None = None,
    ):
        # 重排**默认关闭**（见 ARCHITECTURE.md 7.3 末的实测与调研）：
        #   1. 主流 coding agent 都不用 Cross-Encoder 重排
        #      （Cursor 万亿向量也不用；Claude Code 纯 Glob+Grep）
        #   2. 它要额外 1077 MB 模型，而 embedding 只要 91 MB
        #   3. 实测：关掉后 top1 仍是 7/7、平均返回轮次也是 1.3 ——
        #      与有重排完全持平（靠向量距离门槛替代）
        #
        # 想开的话设环境变量：AGENT_ENABLE_RERANK=1
        if enable_rerank is None:
            enable_rerank = (
                os.environ.get("AGENT_ENABLE_RERANK", "0").strip() == "1"
            )
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.RLock()
        self.max_distance = max_distance
        self.top_k = top_k
        self.min_rerank_score = min_rerank_score
        self._model = None
        self._reranker = None
        self._dim = 0
        self._vec_ok = _load_vec_extension(self.conn)
        self._model_name = model_name
        self._reranker_name = reranker_name
        self._enable_rerank = enable_rerank
        # 模型缓存目录：默认项目内 .models/，不落 %TEMP%
        self._cache_dir = cache_dir or DEFAULT_CACHE_DIR
        os.makedirs(self._cache_dir, exist_ok=True)
        # 最近一次降级原因，便于排查「向量化为什么不可用」
        self.last_error = ""
        self._ensure_schema()

    # ---------- schema ----------
    def _ensure_schema(self) -> None:
        with self._lock:
            # ---- 旧结构（按单条消息）----
            # 保留用于兼容与迁移；新逻辑用 turns/children。
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT '',
                    UNIQUE(thread_id, message_id)
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_thread "
                "ON messages(thread_id)"
            )

            # ---- 父块：一整轮问答 ----
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    user_content TEXT NOT NULL DEFAULT '',
                    assistant_content TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT '',
                    UNIQUE(thread_id, turn_index)
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_thread "
                "ON turns(thread_id)"
            )

            # ---- 子块：句子级，用于精准检索 ----
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS children (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_id INTEGER NOT NULL,
                    field TEXT NOT NULL DEFAULT 'assistant',
                    content TEXT NOT NULL DEFAULT '',
                    start_pos INTEGER NOT NULL DEFAULT 0,
                    end_pos INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(turn_id, field, start_pos)
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_children_turn "
                "ON children(turn_id)"
            )

            if self._vec_ok:
                dim = self._embedding_dim()
                if dim:
                    self.conn.execute(
                        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_messages "
                        f"USING vec0(embedding float[{dim}])"
                    )
                    # 子块向量：检索用这个
                    self.conn.execute(
                        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_children "
                        f"USING vec0(embedding float[{dim}])"
                    )
            self.conn.commit()

    # ---------- embedding ----------
    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir),
            )
        return self._model

    def _embedding_dim(self) -> int:
        if self._dim:
            return self._dim
        try:
            vec = next(iter(self._get_model().embed(["dim probe"])))
            self._dim = len(vec)
        except Exception as exc:
            # 不静默：记录原因，便于排查「向量化为什么不可用」
            self._dim = 0
            self.last_error = f"embedding 不可用: {type(exc).__name__}: {exc}"
        return self._dim

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        return [np.asarray(v, dtype=np.float32)
                for v in self._get_model().embed(texts)]

    def _get_reranker(self):
        """懒加载 Cross-Encoder 重排器。失败返回 None（降级为不重排）。"""
        if not self._enable_rerank:
            return None
        if self._reranker is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._reranker = TextCrossEncoder(
                    model_name=self._reranker_name,
                    cache_dir=str(self._cache_dir),
                )
            except Exception as exc:
                # 不静默：记录原因
                self._enable_rerank = False
                self.last_error = (
                    f"reranker 不可用: {type(exc).__name__}: {exc}"
                )
                return None
        return self._reranker

    def health(self) -> dict:
        """返回各能力的真实状态与降级原因，便于排查。"""
        return {
            "vec_extension": self._vec_ok,
            "semantic": self.semantic_available,
            "rerank": self.rerank_available,
            "dim": self._dim,
            "cache_dir": str(self._cache_dir),
            "last_error": self.last_error,
        }

    @property
    def rerank_available(self) -> bool:
        return self._get_reranker() is not None

    @property
    def semantic_available(self) -> bool:
        """语义检索是否可用（sqlite-vec + embedding 模型都就绪）。"""
        return self._vec_ok and self._embedding_dim() > 0

    # ---------- 写入 ----------
    def index_turns(self, thread_id: str, messages: list[Any]) -> int:
        """按「轮」建立父子块索引，返回新增/更新的轮数。

        父块 = 一整轮问答；子块 = 轮内的一句话。

        **必须支持更新未完成的轮**：中间件在「模型回答之前」就会索引，
        此时该轮只有 user 消息、没有 assistant 回复。若按 turn_index
        简单去重，下一轮再索引时这一轮会被跳过，导致**答案永远进不了库**，
        检索只能命中问题、命不中答案 —— 实测踩过。

        所以：已存在但 assistant_content 为空的轮，允许补全。
        """
        from chunking import build_turn

        turns = _split_messages_into_turns(messages)
        if not turns:
            return 0

        with self._lock:
            existing = {
                r[0]: (r[1] or "")
                for r in self.conn.execute(
                    "SELECT turn_index, assistant_content FROM turns "
                    "WHERE thread_id = ?",
                    (thread_id,),
                )
            }

            changed = 0
            for idx, (user_text, asst_text) in enumerate(turns):
                # 整轮几乎没有信息量时跳过
                if is_low_info(user_text) and is_low_info(asst_text):
                    continue

                if idx in existing:
                    # 已存在：只有当此前缺答案、现在有答案时才补全
                    old_asst = existing[idx]
                    if old_asst.strip() or not asst_text.strip():
                        continue
                    self.conn.execute(
                        "UPDATE turns SET assistant_content = ? WHERE "
                        "thread_id = ? AND turn_index = ?",
                        (asst_text, thread_id, idx),
                    )
                    turn_id = self.conn.execute(
                        "SELECT id FROM turns WHERE thread_id = ? AND turn_index = ?",
                        (thread_id, idx),
                    ).fetchone()[0]
                    # 清掉旧子块（只有问题），按完整问答重建
                    old_child_ids = [
                        r[0] for r in self.conn.execute(
                            "SELECT id FROM children WHERE turn_id = ?", (turn_id,))
                    ]
                    for cid in old_child_ids:
                        self.conn.execute(
                            "DELETE FROM vec_children WHERE rowid = ?", (cid,))
                    self.conn.execute(
                        "DELETE FROM children WHERE turn_id = ?", (turn_id,))
                    self._insert_children(turn_id, idx, user_text, asst_text)
                    changed += 1
                    continue

                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO turns "
                    "(thread_id, turn_index, user_content, assistant_content) "
                    "VALUES (?, ?, ?, ?)",
                    (thread_id, idx, user_text, asst_text),
                )
                if not cur.rowcount:
                    continue
                turn_id = cur.lastrowid
                self._insert_children(turn_id, idx, user_text, asst_text)
                changed += 1

            self.conn.commit()
            return changed

    def _insert_children(self, turn_id: int, idx: int,
                         user_text: str, asst_text: str) -> None:
        """为某一轮插入子块及其向量。"""
        from chunking import build_turn

        turn = build_turn(idx, user_text, asst_text)
        child_rows: list[tuple[int, str, str, int, int]] = []
        for c in turn.children:
            if is_low_info(c.text):
                continue
            child_rows.append((turn_id, c.field, c.text, c.start, c.end))
            self.conn.execute(
                "INSERT OR IGNORE INTO children "
                "(turn_id, field, content, start_pos, end_pos) "
                "VALUES (?, ?, ?, ?, ?)",
                (turn_id, c.field, c.text, c.start, c.end),
            )

        if self._vec_ok and child_rows:
            try:
                vecs = self._embed([r[2] for r in child_rows])
                ids = [
                    row[0] for row in self.conn.execute(
                        "SELECT id FROM children WHERE turn_id = ? ORDER BY id",
                        (turn_id,))
                ]
                for cid, vec in zip(ids, vecs):
                    self.conn.execute(
                        "INSERT INTO vec_children(rowid, embedding) VALUES (?, ?)",
                        (cid, vec.tobytes()),
                    )
            except Exception as exc:
                self.last_error = f"写向量失败: {type(exc).__name__}: {exc}"
                self._vec_ok = False

    def index_messages(self, thread_id: str, messages: list[Any]) -> int:
        """把消息增量写入索引，返回新增条数。

        用 (thread_id, message_id) 去重，重复调用不会重复索引。
        """
        from context_manager import message_content, message_role

        rows: list[tuple[str, str, str]] = []
        for i, m in enumerate(messages):
            mid = getattr(m, "id", None)
            if not mid:
                # 没有 id 的消息（如临时构造）用「角色+位置+内容前缀」兜底
                mid = f"{message_role(m)}#{i}#{message_content(m)[:40]}"
            rows.append((str(mid), message_role(m), message_content(m)))

        if not rows:
            return 0

        with self._lock:
            existing = {
                r[0]
                for r in self.conn.execute(
                    "SELECT message_id FROM messages WHERE thread_id = ?",
                    (thread_id,),
                )
            }
            fresh = [(mid, role, text) for mid, role, text in rows
                     if mid not in existing and not is_low_info(text)]
            if not fresh:
                return 0

            new_ids: list[int] = []
            for mid, role, text in fresh:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO messages "
                    "(thread_id, message_id, role, content) VALUES (?, ?, ?, ?)",
                    (thread_id, mid, role, text),
                )
                if cur.rowcount:
                    new_ids.append(cur.lastrowid)

            # 向量索引（失败不影响原文存储）
            if self._vec_ok and new_ids:
                try:
                    vecs = self._embed([text for _, _, text in fresh
                                        if text.strip()])
                    # 与 new_ids 一一对应（fresh 已过滤空内容）
                    for rid, vec in zip(new_ids, vecs):
                        self.conn.execute(
                            "INSERT INTO vec_messages(rowid, embedding) "
                            "VALUES (?, ?)",
                            (rid, vec.tobytes()),
                        )
                except Exception:
                    self._vec_ok = False

            self.conn.commit()
            return len(new_ids)

    # ---------- 检索 ----------
    def retrieve_turns(
        self,
        thread_id: str,
        query: str,
        top_k: int | None = None,
        exclude_user_prefixes: set[str] | None = None,
    ) -> list[dict]:
        """父子块检索：**用子块精准匹配，返回整轮父块 + 命中高亮**。

        流程：
          1. 子块级 BM25 + 向量检索（细粒度，精准）
          2. 按父块聚合：同一轮里多个子块命中时，取最高分作为该轮分数
          3. RRF 融合 + Cross-Encoder 重排（用「命中的子块 + 查询」打分）
          4. 返回整轮，并标注命中的句子区间供高亮

        为什么这样设计：
          单条消息做检索单元时，答案常常是「半个答案」，
          reranker 会给很低的分（实测 -7.20）。
          而整轮直接做检索单元又会被长文本稀释。
          父子块把「检索粒度」和「返回粒度」解耦，两者各取所需。

        Args:
            exclude_user_prefixes: 需要排除的轮次（用用户问题的前缀标识）。
                用于避免检索结果与热窗口重复 —— 窗口里已有的内容
                再注入一次既浪费 token，也可能让模型困惑。

        Returns:
            [{"turn_id", "turn_index", "user", "assistant",
              "score", "highlights", "rendered"}, ...]
        """
        from hybrid_retrieval import BM25, rrf_fuse

        k = top_k or self.top_k
        exclude_prefixes = {
            (p or "").strip() for p in (exclude_user_prefixes or set())
            if (p or "").strip()
        }

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT c.id, c.turn_id, c.field, c.content,
                       c.start_pos, c.end_pos,
                       t.turn_index, t.user_content, t.assistant_content
                FROM children c
                JOIN turns t ON t.id = c.turn_id
                WHERE t.thread_id = ?
                ORDER BY c.id
                """,
                (thread_id,),
            ).fetchall()

        if not rows:
            return []

        child_meta = {
            r[0]: {
                "turn_id": r[1], "field": r[2], "content": r[3],
                "start": r[4], "end": r[5],
                "turn_index": r[6],
                "user": r[7], "assistant": r[8],
            }
            for r in rows
        }

        # --- 路 1：子块 BM25 ---
        bm25 = BM25()
        for cid, meta in child_meta.items():
            bm25.add(str(cid), meta["content"])
        bm25.finalize()
        bm25_hits = bm25.search(query, k * 5)

        # --- 路 2：子块向量 ---
        vec_hits: list[tuple[str, float]] = []
        if self.semantic_available:
            try:
                qv = self._embed([query])[0]
                with self._lock:
                    vr = self.conn.execute(
                        """
                        SELECT rowid, distance FROM vec_children
                        WHERE embedding MATCH ? AND k = ?
                        ORDER BY distance
                        """,
                        (qv.tobytes(), k * 5),
                    ).fetchall()
                vec_hits = [(str(rid), dist) for rid, dist in vr
                            if rid in child_meta and dist <= self.max_distance]
            except Exception:
                pass

        # --- RRF 融合（子块级）---
        fused = rrf_fuse(bm25_hits, vec_hits)

        # --- 按父块聚合 ---
        # 注意：不能在这里用 RRF 分挑「代表子块」——因为最终排序用的是
        # reranker，两阶段信号不一致会选错代表。
        # 实测：查询「B+ 树是什么」时，问题子块 RRF 更高被选为代表，
        # 但 reranker 给问题子块 -10.20、给答案子块 5.63，
        # 结果整轮被一个错误代表拉低到 -11.70。
        # 所以这里保留该轮**所有**命中子块，交给 reranker 决定。
        by_turn: dict[int, list[dict]] = {}
        for h in fused:
            meta = child_meta.get(int(h.message_id))
            if not meta:
                continue
            by_turn.setdefault(meta["turn_id"], []).append({
                "rrf": h.rrf_score,
                "child_id": int(h.message_id),
                "paths": h.paths,
                # 保留向量距离：无重排时它是唯一的置信度信号。
                "vector_distance": h.vector_distance,
                "meta": meta,
            })

        if not by_turn:
            return []

        # --- Cross-Encoder 重排 ---
        # 三个关键处理：
        #
        # 1. **取 max(原句分, 拼接分)**
        #    实测 6 条样本里，拼接更优 3 次、不拼接更优 3 次，没有一律更好的方案：
        #      查询              不拼接   拼接
        #      JVM 调优要看什么   -1.42   9.00   ← 拼接好
        #      循环依赖怎么处理    6.57   3.98   ← 原句好
        #      B+ 树是什么        5.63   2.82   ← 原句好
        #    所以两者都算，取较高分。代价是 reranker 调用次数翻倍。
        #
        # 2. **user 子块降权**：用户的问题已经在对话历史里，
        #    重复检索它没有价值，还会挤掉真正的答案。
        #
        # 3. 拼接时把所属问题放在答案前面，提供上下文。
        reranker = self._get_reranker()

        # 展平成「候选 = (轮, 子块)」对，让 reranker 在子块级别排序
        flat: list[dict] = []
        for tid, items in by_turn.items():
            for it in items:
                it["turn_id"] = tid
                flat.append(it)

        if reranker is not None:
            try:
                raws = [c["meta"]["content"] for c in flat]
                concats = [
                    f"{c['meta']['user']}\n{c['meta']['content']}"
                    if c["meta"]["field"] == "assistant"
                    else c["meta"]["content"]
                    for c in flat
                ]
                raw_scores = list(reranker.rerank(query, raws))
                concat_scores = list(reranker.rerank(query, concats))
                for c, s1, s2 in zip(flat, raw_scores, concat_scores):
                    c["score"] = max(float(s1), float(s2))
            except Exception:
                for c in flat:
                    c["score"] = 0.0
        else:
            for c in flat:
                c["score"] = 0.0

        # user 子块降权
        # 分两档：
        #   - 普通降权：用户问题已在历史里，检索价值低于答案
        #   - 重复查询额外降权：查询与历史问题几乎一样时，
        #     问题子块没有检索价值（用户要的是答案，不是再看一遍自己的问题）
        q_norm = _normalize_for_dup(query)
        for c in flat:
            if c["meta"]["field"] != "user":
                continue
            c["score"] -= USER_CHILD_PENALTY
            hist_q = _normalize_for_dup(c["meta"]["content"])
            if _is_duplicate(q_norm, hist_q):
                c["score"] -= DUPLICATE_QUERY_PENALTY
                c["duplicate_query"] = True

        # 按轮取最高分子块作为该轮代表
        best_by_turn: dict[int, dict] = {}
        for c in flat:
            tid = c["turn_id"]
            if tid not in best_by_turn or c["score"] > best_by_turn[tid]["score"]:
                best_by_turn[tid] = c

        candidates = sorted(best_by_turn.values(), key=lambda c: -c["score"])

        # 排除热窗口里已有的轮次（按用户问题前缀匹配）。
        # 窗口里已有的内容再注入一次既浪费 token，也可能让模型困惑。
        #
        # 注意：调用方传进来的可能已经是截断后的前缀，长度不一定相同，
        # 所以用「双向 startswith」判断，不能直接切片后比对
        # （实测踩过：按最短长度再截一次，两边长度不一致就匹配不上）。
        if exclude_prefixes:
            def _is_hot(user_text: str) -> bool:
                u = (user_text or "").strip()
                if not u:
                    return False
                for p in exclude_prefixes:
                    if u.startswith(p) or p.startswith(u[:len(p)]):
                        return True
                return False

            candidates = [c for c in candidates
                          if not _is_hot(c["meta"]["user"])]

        # 低置信过滤：**两套门槛，按是否有重排分数二选一**。
        #
        # 有重排：用重排分数（`min_rerank_score`）。
        # 无重排：score 恒为 0.0，那个门槛恒真、完全失效 ——
        #        必须改用**向量距离**（`MIN_VECTOR_CONFIDENCE`）。
        #
        # **关键：距离要按「该轮最近的子块」算，不能用代表子块的。**
        # 实测踩过：`循环依赖怎么处理` 这轮里，答案子块距离 0.4245（很近），
        # 但问题子块距离 1.02（很远）。无重排时代表子块按 RRF 选，
        # 而 RRF 相邻排名只差 0.0003，很容易选到问题子块 ——
        # 用它的距离做判定，整轮被误杀，正确答案就这样丢了。
        #
        # 所以必须回看该轮**所有**命中子块，取最小距离。
        if self.rerank_available:
            candidates = [c for c in candidates
                          if c["score"] >= self.min_rerank_score]
        else:
            kept = []
            for c in candidates:
                # 汇总该轮全部命中子块的距离
                dists = [
                    it.get("vector_distance")
                    for it in by_turn.get(c["turn_id"], [])
                    if it.get("vector_distance") is not None
                ]
                if not dists:
                    # 纯 BM25 命中（无向量）→ 无法用距离判定，保留
                    kept.append(c)
                    continue
                if min(dists) <= MIN_VECTOR_CONFIDENCE:
                    c["best_distance"] = min(dists)
                    kept.append(c)
            candidates = kept

        out = []
        for c in candidates[:k]:
            meta = c["meta"]
            from chunking import Turn

            turn = Turn(turn_index=meta["turn_index"],
                        user_content=meta["user"],
                        assistant_content=meta["assistant"])

            # 高亮策略：
            # - 命中答案子块 → 高亮答案里的那句
            # - 命中问题子块 → 不高亮问题，改高亮该轮的答案开头
            #   （用户要的是答案，不是再看一遍自己的问题）
            if meta["field"] == "assistant":
                highlights = [("assistant", meta["start"], meta["end"])]
            else:
                highlights = _answer_head_span(meta["assistant"])

            out.append({
                "turn_id": meta["turn_id"],
                "turn_index": meta["turn_index"],
                "user": meta["user"],
                "assistant": meta["assistant"],
                "matched_child": meta["content"],
                "matched_field": meta["field"],
                "score": c["score"],
                "rrf_score": c["rrf"],
                "paths": c["paths"],
                "highlights": highlights,
                "rendered": turn.render(highlights),
            })

        # --- 冲突检测（子块级）---
        # 粒度必须是子块，不是消息、也不是轮：
        #   - 消息：已合并进轮，拿不到单条
        #   - 轮：一轮内可能同时含正反说法（用户说 1GB、助手说 4GB）
        #   - 子块：正好是「一句话」，矛盾就是两句之间的
        out = self._attach_conflicts(out, embed_fn=self._embed
                                     if self.semantic_available else None)
        return out

    def _attach_conflicts(self, turns: list[dict], embed_fn=None) -> list[dict]:
        """在返回结果上附加「子块冲突」，**跨轮检测**。

        粒度必须是子块：
          - 消息：已合并进轮，拿不到单条
          - 轮：一轮内可能同时含正反说法（用户说 1GB、助手说 4GB）
          - 子块：正好是「一句话」，矛盾就是两句之间的

        而且必须**跨轮**：矛盾常常出现在不同轮之间
        （第 1 轮说"是 1/4"，第 2 轮说"不对，应该是 1GB"）。
        只在轮内比较会漏掉这类。

        检出的冲突挂到**后出现的那一轮**上（后出现的通常是修正/反驳）。
        """
        from hybrid_retrieval import Hit, detect_fact_conflicts

        if not turns:
            return turns

        turn_ids = [t["turn_id"] for t in turns]
        with self._lock:
            placeholders = ",".join("?" * len(turn_ids))
            rows = self.conn.execute(
                f"""
                SELECT c.turn_id, c.field, c.content
                FROM children c
                WHERE c.turn_id IN ({placeholders})
                ORDER BY c.turn_id, c.id
                """,
                tuple(turn_ids),
            ).fetchall()

        # 展平成「子块列表」，带上所属轮
        all_children: list[tuple[int, str, str]] = [
            (tid, field, content) for tid, field, content in rows
        ]

        hits = [
            Hit(message_id=f"{tid}:{i}", content=content, role=field)
            for i, (tid, field, content) in enumerate(all_children)
        ]
        found = detect_fact_conflicts(hits, embed=embed_fn)

        # 把冲突挂到「后出现的那一轮」
        turn_order = {t["turn_id"]: t["turn_index"] for t in turns}
        by_turn: dict[int, list[dict]] = {}
        for a, b, why in found:
            ta = int(a.message_id.split(":")[0])
            tb = int(b.message_id.split(":")[0])
            target = ta if turn_order.get(ta, 0) >= turn_order.get(tb, 0) else tb
            by_turn.setdefault(target, []).append(
                {"a": a.content, "b": b.content, "why": why})

        for t in turns:
            t["conflicts"] = by_turn.get(t["turn_id"], [])
        return turns

    def search(
        self,
        thread_id: str,
        query: str,
        top_k: int | None = None,
        exclude_ids: set[str] | None = None,
    ) -> list[dict]:
        """单路检索（保留给简单场景/兼容旧调用）。

        需要融合、冲突检测、拒答时用 `retrieve()`。
        """
        k = top_k or self.top_k
        exclude = exclude_ids or set()

        if self.semantic_available:
            hits = self._search_semantic(thread_id, query, k)
            if hits:
                return [h for h in hits if h["message_id"] not in exclude]
            return []
        return self._search_keyword(thread_id, query, k, exclude)

    def retrieve(
        self,
        thread_id: str,
        query: str,
        top_k: int | None = None,
        exclude_ids: set[str] | None = None,
    ):
        """混合检索：BM25 + 向量 → RRF 融合 → 冲突检测 → 低置信拒答。

        这是给主流程用的入口。返回 `RetrievalResult`。
        """
        from hybrid_retrieval import (
            BM25,
            Hit,
            RetrievalResult,
            detect_fact_conflicts,
            detect_intent_conflict,
            rrf_fuse,
            rerank_hits,
            should_refuse,
            should_refuse_by_consensus,
        )

        k = top_k or self.top_k
        exclude = exclude_ids or set()

        # 取该会话的全部消息，供 BM25 建索引（会话内消息量可控）
        with self._lock:
            rows = self.conn.execute(
                "SELECT message_id, role, content FROM messages "
                "WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()

        if not rows:
            return RetrievalResult(hits=[], refused=True,
                                   reason="该会话没有可检索的历史")

        content_of = {mid: content for mid, _role, content in rows}
        role_of = {mid: role for mid, role, _c in rows}

        # --- 路 1：BM25 ---
        bm25 = BM25()
        for mid, _role, content in rows:
            if mid in exclude:
                continue
            bm25.add(mid, content)
        bm25.finalize()
        bm25_hits = [(mid, score) for mid, score in bm25.search(query, k * 3)
                     if mid not in exclude]

        # --- 路 2：向量 ---
        # 注意：这里也按 max_distance 过滤。否则无关查询会带着
        # 「距离 1.2 的弱相关结果」进入融合，拉高 RRF 分导致无法拒答。
        vector_hits: list[tuple[str, float]] = []
        if self.semantic_available:
            vec = self._search_semantic(thread_id, query, k * 3)
            vector_hits = [(h["message_id"], h["distance"]) for h in vec
                           if h["message_id"] not in exclude
                           and h["distance"] <= self.max_distance]

        # --- 融合 ---
        fused = rrf_fuse(bm25_hits, vector_hits)
        for h in fused:
            h.content = content_of.get(h.message_id, h.content)
            h.role = role_of.get(h.message_id, h.role)
        fused = fused[:k]

        if not fused:
            return RetrievalResult(hits=[], refused=True,
                                   reason="没有检索到相关内容")

        # --- 问答对绑定 ---
        # 召回「问题」时，把紧随其后的「回答」一起带出。
        # 否则会出现：召回了"Spring 循环依赖怎么解决"，却丢了"用三级缓存"这个答案。
        fused = self._attach_answers(thread_id, fused, exclude)

        # --- Cross-Encoder 重排 ---
        # RRF 只融合排名，丢失了相关程度；reranker 直接给 (query, doc) 打分，
        # 输出的 logit 是真实相关度，可用于排序和低置信拒答。
        fused = rerank_hits(query, fused, self._get_reranker())
        fused = fused[:k]

        # --- 拒答（基于重排分数）---
        refused, reason = should_refuse(fused)
        if refused:
            return RetrievalResult(hits=fused, refused=True, reason=reason)

        # --- 拒答（基于共识）---
        # 补充关卡：分数够但结果各说各话时，仍应拒答。
        embed_fn = self._embed if self.semantic_available else None
        refused, reason = should_refuse_by_consensus(fused, embed=embed_fn)
        if refused:
            return RetrievalResult(hits=fused, refused=True, reason=reason)

        # --- 冲突 ---
        # 传入 embed，让「是否同一主题」用语义判断而不是字面相似度
        # （字面 Jaccard 对同义不同说法太脆弱，实测可低至 0.12）
        conflicts = detect_fact_conflicts(fused, embed=embed_fn)
        intent_conflict, intent_detail = detect_intent_conflict(fused)

        return RetrievalResult(
            hits=fused,
            refused=False,
            reason="",
            conflicts=conflicts,
            intent_conflict=intent_conflict,
            intent_detail=intent_detail,
        )

    def _attach_answers(self, thread_id: str, hits: list, exclude: set[str]) -> list:
        """召回 user 消息时，把它之后的 assistant 回复一并带上。

        对话历史是「问-答」成对出现的。只召回问题会让模型看到
        "Spring 循环依赖怎么解决" 却看不到 "用三级缓存" 这个答案，
        等于召回了半条信息。

        只补紧随其后的那一条 assistant 消息，不扩大范围。
        """
        from hybrid_retrieval import Hit

        if not hits:
            return hits

        with self._lock:
            rows = self.conn.execute(
                "SELECT message_id, role, content FROM messages "
                "WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()

        order = {mid: i for i, (mid, _r, _c) in enumerate(rows)}
        content_of = {mid: c for mid, _r, c in rows}
        role_of = {mid: r for mid, r, _c in rows}

        have = {h.message_id for h in hits}
        extra: list = []
        for h in hits:
            if role_of.get(h.message_id) not in ("human", "user"):
                continue
            idx = order.get(h.message_id)
            if idx is None or idx + 1 >= len(rows):
                continue
            nxt_id, nxt_role, nxt_content = rows[idx + 1]
            if nxt_role not in ("ai", "assistant"):
                continue
            if nxt_id in have or nxt_id in exclude:
                continue
            # 答案继承问题的一半分数：它本身没被检索命中，
            # 但作为「问题的答案」有明确价值。
            extra.append(Hit(
                message_id=nxt_id,
                content=nxt_content,
                role=nxt_role,
                rrf_score=h.rrf_score * 0.5,
                rrf_normalized=h.rrf_normalized * 0.5,
                paths=list(h.paths),
            ))
            have.add(nxt_id)

        # 追加后必须重排：否则「继承半分的答案」会排在低分的问题后面
        return sorted(hits + extra, key=lambda h: -h.rrf_score)

    def _search_semantic(self, thread_id: str, query: str, k: int) -> list[dict]:
        try:
            qv = self._embed([query])[0]
        except Exception:
            return []

        with self._lock:
            # vec0 的 KNN 不支持 join 过滤，先多取一些再按 thread 过滤
            rows = self.conn.execute(
                """
                SELECT v.rowid, v.distance
                FROM vec_messages v
                WHERE v.embedding MATCH ? AND k = ?
                ORDER BY v.distance
                """,
                (qv.tobytes(), max(k * 5, 20)),
            ).fetchall()

            if not rows:
                return []

            by_rowid = {rid: dist for rid, dist in rows}
            placeholders = ",".join("?" * len(by_rowid))
            meta = self.conn.execute(
                f"""
                SELECT id, message_id, role, content
                FROM messages
                WHERE id IN ({placeholders}) AND thread_id = ?
                """,
                (*by_rowid.keys(), thread_id),
            ).fetchall()

        out = []
        for rid, mid, role, content in meta:
            dist = by_rowid[rid]
            if dist > self.max_distance:
                continue
            out.append({
                "message_id": mid,
                "role": role,
                "content": content,
                "distance": float(dist),
                "method": "semantic",
            })
        out.sort(key=lambda x: x["distance"])
        return out[:k]

    def _search_keyword(
        self, thread_id: str, query: str, k: int, exclude: set[str]
    ) -> list[dict]:
        """降级路径：用 LIKE 做粗匹配（中文按二元组切分后逐个试）。"""
        from context_manager import ContextManager

        units = ContextManager.match_units(query)
        if not units:
            return []
        # 取较长的几个单元做 OR 匹配
        keys = sorted(units, key=len, reverse=True)[:5]

        with self._lock:
            rows = self.conn.execute(
                "SELECT message_id, role, content FROM messages "
                "WHERE thread_id = ? ORDER BY id DESC LIMIT 500",
                (thread_id,),
            ).fetchall()

        scored = []
        for mid, role, content in rows:
            if mid in exclude:
                continue
            score = sum(1 for key in keys if key in content)
            if score:
                scored.append((score, {
                    "message_id": mid,
                    "role": role,
                    "content": content,
                    "distance": 1.0 / score,
                    "method": "keyword",
                }))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:k]]

    def close(self) -> None:
        with self._lock:
            self.conn.close()
