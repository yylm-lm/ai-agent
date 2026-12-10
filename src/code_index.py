"""代码库语义索引：把项目里的函数/类建成可检索的向量索引。

为什么需要
----------
`cold_store.py` 索引的是**对话历史**，不是代码。
所以现在找代码只能靠 `search_files`（正则搜内容）和 `glob_files`（按名找）。

Cursor 的实测数据：在 grep 之上叠加语义搜索，agent 准确率提升 12.5%
（区间 6.5%~23.5%）。这是本项目当前最大的能力缺口。

设计原则
--------
**与对话索引完全隔离。** 用独立的表和独立的检索入口，
不改 `cold_store` 的任何现有逻辑 —— 那边有 174 个套件守着。

表结构
------
    code_units    父块：整个函数/类
    code_chunks   子块：函数内的逻辑段
    vec_code_chunks  子块向量（vec0 虚拟表）

为什么存 mtime
--------------
增量索引要判断「这个文件变了吗」。比对 mtime 比比对内容快得多，
而代码文件的时间戳在保存时必然更新。
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from typing import Any

import numpy as np

from code_chunking import MAX_FILE_BYTES, detect_language, split_file

# 单次索引的文件数上限。超了截断并警告 ——
# 一个几十万文件的 monorepo 不该让索引跑一整天。
MAX_FILES_PER_INDEX = 2000

# 索引时跳过的目录名（与 tools_fs.DENY_PATHS 保持一致的思路）。
SKIP_DIRS = {
    ".git", ".hg", ".svn",
    "venv", ".venv", "env", "node_modules",
    ".models", ".hf_home", ".agent_data", ".sandbox",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", ".idea", ".vscode",
    # 测试目录：**默认不索引**。
    #
    # 实测原因：测试代码的注释里满是「压缩」「热窗口」这些业务词
    # （因为它在描述被测行为），会抢占真实实现的排名。
    # 实测 top1 从 69% → 提升的主要来源就是这一条。
    #
    # 需要索引测试代码时传 include_tests=True。
    "tests", "test", "evals",
    # 第三方依赖的 vendored 副本。
    # 实测：项目根下多了一个带 vendor/pypdf 的子项目，
    # 71 个文件里大半是第三方代码，把核心类挤出了 token 预算，
    # 导致「骨架含核心类」断言失败。
    # vendor 和 node_modules 同性质：拉进来的依赖，不是本项目代码。
    "vendor", "third_party", "external",
}

# 检索默认返回几条。
DEFAULT_TOP_K = 5

# 向量距离上限：超过认为不相关。
#
# **实测标定**（本项目 20 条相关 + 5 条无关查询）：
#   相关 top1 距离:  0.6847 ~ 0.9830
#   无关 top1 距离:  0.9242 ~ 1.0848
#
# 两者**重叠**（无关最近的 0.9242 < 相关最远的 0.9830），
# 单靠绝对距离分不开 —— 这是 bge-small 这个量级模型的固有限制。
#
# 取 1.00：比相关最大值略高，保证不误杀；明显无关的能挡掉。
MAX_CODE_DISTANCE = 1.00

# 相对门槛：**未采用**。
#
# 试过「距离超过 最好结果 + 0.10 的丢掉」，实测是退步：
#   top3 从 100% 降到 90%，无关误召回仍有 2/7。
# 原因是真相关查询的候选也常常差得很远（一个函数在 chunking.py，
# 另一个在 context_manager.py，语义距离自然拉大），
# 用相对门槛会把它们一起砍掉。
#
# 保留这个常量的说明价值：将来若换更强的 embedding 模型，
# 相对门槛可能重新变得有用，届时需要重新标定。
RELATIVE_CODE_MARGIN = 0.10

# 这些 kind 的单元在排序时**降权**。
#
# 为什么：`<module>` 的内容是大段 import 和模块文档字符串，
# 几乎每个文件都有一份，语义极其稀释 —— 实测「怎么把对话切成父子块」
# 的 top1 命中的是 chunking.py 的 `<module>`，而不是真正的
# `split_children`。用户要的是能改的函数，不是 import 列表。
_KIND_PENALTY = {
    "module": 0.12,   # 距离 +0.12（越大越差）
    "class": 0.02,    # 类稍微降一点，避免它盖住自己的方法
}


def _workspace_hash(root: str) -> str:
    """给工作区一个稳定标识，用于区分不同项目。"""
    real = os.path.realpath(root)
    return hashlib.sha1(real.encode("utf-8")).hexdigest()[:16]


class CodeIndex:
    """代码库索引。与 ColdStore 独立，共用 embedding 模型。"""

    def __init__(self, db_path: str, cold_store: Any = None):
        """
        Args:
            db_path: 独立的 sqlite 文件（不复用 cold.db）。
            cold_store: 用来复用 `_embed()` 和 `_embedding_dim()`，
                        避免初始化第二个 embedding 模型。
        """
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.RLock()
        self._cold = cold_store
        # **必须显式加载 vec0 扩展**：裸 sqlite3.connect 不带它，
        # 建 vec0 虚拟表会报 "no such module: vec0"。
        # 复用 cold_store 里已经写好的加载函数，避免两份实现。
        from cold_store import _load_vec_extension

        self._vec_ok = _load_vec_extension(self.conn)
        self._ensure_schema()

    # ---------- schema ----------
    def _ensure_schema(self) -> None:
        with self._lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS code_units (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_hash TEXT NOT NULL,
                    path TEXT NOT NULL,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    signature TEXT NOT NULL DEFAULT '',
                    docstring TEXT NOT NULL DEFAULT '',
                    file_mtime REAL NOT NULL DEFAULT 0,
                    UNIQUE(workspace_hash, path, name, start_line)
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_units_ws "
                "ON code_units(workspace_hash)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_units_path "
                "ON code_units(workspace_hash, path)"
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS code_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    unit_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_unit "
                "ON code_chunks(unit_id)"
            )

            # 向量表：维度从 ColdStore 取，**不写字面量**。
            # 也要检查 _vec_ok：扩展没加载成功时建不了虚拟表。
            dim = self._embedding_dim()
            if dim and self._vec_ok:
                self.conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_code_chunks "
                    f"USING vec0(embedding float[{dim}])"
                )
            self.conn.commit()

    def _embedding_dim(self) -> int:
        if self._cold is not None:
            try:
                return int(self._cold._embedding_dim() or 0)
            except Exception:  # noqa: BLE001
                return 0
        return 0

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        if self._cold is None:
            raise RuntimeError("没有可用的 embedding 模型（未传 cold_store）")
        return self._cold._embed(texts)

    @property
    def semantic_available(self) -> bool:
        """向量能力是否可用（模型加载成功）。"""
        return bool(self._embedding_dim())

    # ---------- 索引 ----------
    @staticmethod
    def _iter_files(root: str, include_tests: bool = False):
        """遍历源码文件，跳过黑名单目录。"""
        skip = set(SKIP_DIRS)
        if include_tests:
            skip -= {"tests", "test", "evals"}

        for dirpath, dirnames, filenames in os.walk(root):
            # 就地修改 dirnames 才能阻止 os.walk 进入
            dirnames[:] = [
                d for d in dirnames
                if d not in skip and not d.startswith(".")
            ]
            for name in filenames:
                if not detect_language(name):
                    continue
                full = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(full) > MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                yield full

    def index_code(self, root: str, incremental: bool = True,
                   verbose: bool = False,
                   include_tests: bool = False) -> dict:
        """索引一个代码库。

        Args:
            root: 项目根目录。
            incremental: True 时只处理新增/修改的文件（比对 mtime）。
            verbose: 打印进度。
            include_tests: 是否索引测试目录（默认否，见 SKIP_DIRS 的说明）。

        Returns:
            {"files": 处理的文件数, "units": 单元数,
             "chunks": 子块数, "skipped": 跳过的文件数,
             "truncated": 是否因上限截断}
        """
        root = os.path.realpath(root)
        ws = _workspace_hash(root)

        # 已有文件的 mtime
        existing: dict[str, float] = {}
        if incremental:
            with self._lock:
                for path, mtime in self.conn.execute(
                    "SELECT DISTINCT path, file_mtime FROM code_units "
                    "WHERE workspace_hash = ?", (ws,)
                ):
                    existing[path] = mtime

        files_done = 0
        units_total = 0
        chunks_total = 0
        skipped = 0
        truncated = False

        for full in self._iter_files(root, include_tests=include_tests):
            if files_done >= MAX_FILES_PER_INDEX:
                truncated = True
                break

            rel = os.path.relpath(full, root).replace(os.sep, "/")
            try:
                mtime = os.path.getmtime(full)
            except OSError:
                skipped += 1
                continue

            if incremental and existing.get(rel) == mtime:
                continue  # 没变，跳过

            try:
                units = split_file(full)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue

            if not units:
                skipped += 1
                continue

            # 先清掉这个文件的旧记录（改过的文件要重建）
            self._delete_file(ws, rel)

            n_u, n_c = self._insert_units(ws, rel, mtime, units)
            units_total += n_u
            chunks_total += n_c
            files_done += 1

            if verbose and files_done % 20 == 0:
                print(f"  已索引 {files_done} 个文件...")

        with self._lock:
            self.conn.commit()

        return {
            "files": files_done,
            "units": units_total,
            "chunks": chunks_total,
            "skipped": skipped,
            "truncated": truncated,
        }

    def _delete_file(self, ws: str, rel: str) -> None:
        with self._lock:
            ids = [r[0] for r in self.conn.execute(
                "SELECT id FROM code_units WHERE workspace_hash = ? "
                "AND path = ?", (ws, rel))]
            for uid in ids:
                chunk_ids = [r[0] for r in self.conn.execute(
                    "SELECT id FROM code_chunks WHERE unit_id = ?", (uid,))]
                for cid in chunk_ids:
                    if self.semantic_available:
                        try:
                            self.conn.execute(
                                "DELETE FROM vec_code_chunks WHERE rowid = ?",
                                (cid,))
                        except sqlite3.Error:
                            pass
                self.conn.execute(
                    "DELETE FROM code_chunks WHERE unit_id = ?", (uid,))
            self.conn.execute(
                "DELETE FROM code_units WHERE workspace_hash = ? AND path = ?",
                (ws, rel))

    @staticmethod
    def _index_prefix(unit) -> str:
        """建索引时给子块加的语境前缀。

        内容：`kind 名字 签名`，再加 docstring 首行。
        这些都是强语义信号，而子块正文（函数体）常常不含它们。
        """
        parts = [f"{unit.kind} {unit.name}"]
        if unit.signature:
            parts.append(unit.signature)
        doc = (unit.docstring or "").strip()
        if doc:
            # 只取第一行：docstring 后面常有长段说明，会稀释信号
            first = doc.splitlines()[0].strip()
            if first:
                parts.append(first[:120])
        return "  ".join(parts)

    def _insert_units(self, ws: str, rel: str, mtime: float,
                      units: list) -> tuple[int, int]:
        """写入单元与子块，返回 (单元数, 子块数)。"""
        n_units = 0
        n_chunks = 0

        # **建索引用的文本 = 语境前缀 + 子块正文。**
        #
        # 为什么必须加前缀：实测 `update_from_messages` 的 chunk 是从
        # docstring 开始的（不含 `def` 那行），于是「函数名 + 参数」
        # 这个最强的语义信号完全丢失 —— 查「滚动状态怎么记录」时
        # 它排不进 top8，因为正文里没有「记录」这个词。
        #
        # 加上 `def update_from_messages(...)` 之后，函数名本身就带
        # 「update / messages / state」这些关键词，语义命中率显著提升。
        # 这与 chunking.py 的 CONTEXT_PREFIX（【上下文：{heading}】）同思路。
        #
        # 注意：**前缀只用于建索引，不存进 code_chunks.text** ——
        # 返回给模型看的应该是原文，不是加了人工前缀的版本。
        texts: list[str] = []
        for u in units:
            prefix = self._index_prefix(u)
            for c in u.chunks:
                texts.append(f"{prefix}\n{c.text}")
        vectors: list[np.ndarray] = []
        if texts and self.semantic_available:
            try:
                vectors = self._embed(texts)
            except Exception:  # noqa: BLE001
                vectors = []

        vi = 0
        with self._lock:
            for u in units:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO code_units "
                    "(workspace_hash, path, name, kind, start_line, "
                    " end_line, signature, docstring, file_mtime) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (ws, rel, u.name, u.kind, u.start_line, u.end_line,
                     u.signature[:500], u.docstring[:1000], mtime),
                )
                if cur.rowcount == 0:
                    # 已存在（UNIQUE 冲突），跳过它的子块
                    vi += len(u.chunks)
                    continue
                uid = cur.lastrowid
                n_units += 1

                for c in u.chunks:
                    cc = self.conn.execute(
                        "INSERT INTO code_chunks "
                        "(unit_id, text, start_line, end_line) "
                        "VALUES (?,?,?,?)",
                        (uid, c.text, c.start_line, c.end_line),
                    )
                    cid = cc.lastrowid
                    n_chunks += 1
                    if vectors and vi < len(vectors):
                        try:
                            self.conn.execute(
                                "INSERT INTO vec_code_chunks "
                                "(rowid, embedding) VALUES (?, ?)",
                                (cid, vectors[vi].tobytes()),
                            )
                        except sqlite3.Error:
                            pass
                    vi += 1
        return n_units, n_chunks

    # ---------- 检索 ----------
    def retrieve_code(self, query: str, top_k: int = DEFAULT_TOP_K,
                      root: str | None = None) -> list[dict]:
        """语义检索代码。

        Args:
            query: 自然语言描述，如 "哪里处理 token 过期"。
            top_k: 返回几条。
            root: 限定工作区；None 则不限定（单项目场景）。

        Returns:
            [{"path", "name", "kind", "start_line", "end_line",
              "signature", "docstring", "text", "score"}, ...]
        """
        q = (query or "").strip()
        if not q:
            return []

        ws_filter = ""
        params_tail: tuple = ()
        if root:
            ws_filter = " AND u.workspace_hash = ? "
            params_tail = (_workspace_hash(root),)

        # 无向量能力：退回按名字/签名匹配（至少能用）
        if not self.semantic_available:
            return self._retrieve_by_text(q, top_k, ws_filter, params_tail)

        try:
            qv = self._embed([q])[0]
        except Exception:  # noqa: BLE001
            return self._retrieve_by_text(q, top_k, ws_filter, params_tail)

        with self._lock:
            # 先多取一些，再按工作区过滤（vec0 的 KNN 不支持 join）
            rows = self.conn.execute(
                "SELECT rowid, distance FROM vec_code_chunks "
                "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (qv.tobytes(), max(top_k * 20, 100)),
            ).fetchall()

            scored: list[dict] = []
            for rowid, dist in rows:
                if dist > MAX_CODE_DISTANCE:
                    continue
                row = self.conn.execute(
                    "SELECT c.text, c.start_line, c.end_line, "
                    "       u.path, u.name, u.kind, u.signature, "
                    "       u.docstring, u.workspace_hash "
                    "FROM code_chunks c JOIN code_units u "
                    "  ON u.id = c.unit_id "
                    "WHERE c.id = ?" + ws_filter,
                    (rowid, *params_tail),
                ).fetchone()
                if not row:
                    continue
                kind = row[5]
                # **按 kind 降权**：module 单元是大段 import，语义稀释；
                # 类单元容易盖住它自己的方法。见 _KIND_PENALTY 的说明。
                adjusted = float(dist) + _KIND_PENALTY.get(kind, 0.0)
                scored.append({
                    "path": row[3],
                    "name": row[4],
                    "kind": kind,
                    "start_line": row[1],
                    "end_line": row[2],
                    "signature": row[6],
                    "docstring": row[7],
                    "text": row[0],
                    "score": adjusted,
                })

        # 同一 (path, name) 只保留最高分那条：
        # 一个函数有多个 chunk 命中时，重复返回没有意义。
        scored.sort(key=lambda x: x["score"])
        seen: set[tuple[str, str]] = set()
        out: list[dict] = []
        for item in scored:
            key = (item["path"], item["name"])
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    def _retrieve_by_text(self, q: str, top_k: int,
                          ws_filter: str, params_tail: tuple) -> list[dict]:
        """无向量时的降级：按名字/签名/内容做子串匹配。"""
        like = f"%{q}%"
        with self._lock:
            rows = self.conn.execute(
                "SELECT u.path, u.name, u.kind, u.start_line, u.end_line, "
                "       u.signature, u.docstring, c.text "
                "FROM code_units u LEFT JOIN code_chunks c "
                "  ON c.unit_id = u.id "
                "WHERE (u.name LIKE ? OR u.signature LIKE ? "
                "       OR c.text LIKE ?)" + ws_filter +
                " LIMIT ?",
                (like, like, like, *params_tail, top_k),
            ).fetchall()
        return [{
            "path": r[0], "name": r[1], "kind": r[2],
            "start_line": r[3], "end_line": r[4],
            "signature": r[5], "docstring": r[6], "text": r[7] or "",
            "score": 0.0,
        } for r in rows]

    # ---------- 统计 ----------
    def stats(self, root: str | None = None) -> dict:
        """索引规模，用于启动时提示与排查。"""
        with self._lock:
            if root:
                ws = _workspace_hash(root)
                n_units = self.conn.execute(
                    "SELECT COUNT(*) FROM code_units WHERE workspace_hash = ?",
                    (ws,)).fetchone()[0]
                n_files = self.conn.execute(
                    "SELECT COUNT(DISTINCT path) FROM code_units "
                    "WHERE workspace_hash = ?", (ws,)).fetchone()[0]
            else:
                n_units = self.conn.execute(
                    "SELECT COUNT(*) FROM code_units").fetchone()[0]
                n_files = self.conn.execute(
                    "SELECT COUNT(DISTINCT path) FROM code_units"
                ).fetchone()[0]
            n_chunks = self.conn.execute(
                "SELECT COUNT(*) FROM code_chunks").fetchone()[0]
        return {"files": n_files, "units": n_units, "chunks": n_chunks,
                "semantic": self.semantic_available}

    def close(self) -> None:
        with self._lock:
            self.conn.close()
