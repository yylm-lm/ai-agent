"""评估套件：eval_retrieval。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os
import tempfile

from support.results import DIM, RESET, Results
from support.thresholds import RETRIEVAL_MIN_RECALL, RETRIEVAL_MAX_FALSE_ANSWER, RETRIEVAL_MIN_TOP1, RETRIEVAL_MAX_AVG_RETURNED
from data.cases import RETRIEVAL_CONFLICT_CASES, RETRIEVAL_HISTORY, RETRIEVAL_NEGATIVE, RETRIEVAL_OVERLAP_CASES, RETRIEVAL_POSITIVE, RETRIEVAL_RANKING, RETRIEVAL_VAGUE_BUT_OK

def eval_retrieval(r: Results) -> None:
    """父子块检索：子块精准匹配，返回整轮 + 命中高亮。

    设计见 ARCHITECTURE.md 第 14 节。核心：
      - 检索单元 = 句子（子块），精准
      - 返回单元 = 整轮问答（父块），完整
      - 高亮 = 命中的那句，告诉模型重点
    """
    print("\n[6/18] 父子块检索")

    import tempfile

    from langchain_core.messages import AIMessage, HumanMessage

    from cold_store import ColdStore

    def build_store(rows, name):
        path = os.path.join(tempfile.mkdtemp(), f"{name}.db")
        st = ColdStore(path)
        msgs = []
        for role, content in rows:
            msgs.append(HumanMessage(content) if role == "human"
                        else AIMessage(content))
        st.index_turns("t", msgs)
        return st

    store = build_store(RETRIEVAL_HISTORY, "main")
    print(f"         {DIM}语义={store.semantic_available} "
          f"重排={store.rerank_available}{RESET}")

    # --- 正例召回 ---
    # 必须同时检查「关键词在结果里」和「没被误拒」。
    # 只查关键词会漏掉「召回对了但被误拒」的情况（实测踩过）。
    misses = []
    for query, keyword, note in RETRIEVAL_POSITIVE:
        res = store.retrieve_turns("t", query, top_k=4)
        blob = " ".join(x["rendered"] for x in res)
        if keyword not in blob:
            misses.append(f"{query!r} 未取回 {keyword}（{note}）")
    recall_rate = 1 - len(misses) / max(len(RETRIEVAL_POSITIVE), 1)
    for m in misses:
        r.fail(m)
    r.suite("检索召回率", recall_rate >= RETRIEVAL_MIN_RECALL,
            f"{recall_rate:.0%} ({len(RETRIEVAL_POSITIVE)-len(misses)}"
            f"/{len(RETRIEVAL_POSITIVE)})，达标线 {RETRIEVAL_MIN_RECALL:.0%}")

    # --- 排序质量（top1 命中率 + 返回轮次数）---
    #
    # **为什么单独测**：上面的召回率只看「关键词在不在结果里」，
    # `top_k=4` 时几乎必然成立 —— 等于没测排序。
    # 实测：把 enable_rerank 默认改 False，112 个套件仍全绿，
    # 说明重排的差异完全没被覆盖。
    #
    # 两个指标：
    #   top1 命中率 —— 正确答案是否排第一（重排的主要价值）
    #   平均返回轮次数 —— 噪音量（有重排约 1.3，无重排约 2.4）
    top1_hits = 0
    total_returned = 0
    ranking_bad = []
    for query, want_turn, note in RETRIEVAL_RANKING:
        res = store.retrieve_turns("t", query, top_k=4)
        total_returned += len(res)
        if not res:
            ranking_bad.append(f"{query!r} 无结果（{note}）")
            continue
        got_turn = res[0]["turn_index"]
        if got_turn == want_turn:
            top1_hits += 1
        else:
            ranking_bad.append(
                f"{query!r} top1 是第 {got_turn} 轮，期望第 {want_turn} 轮"
                f"（{note}）")
    top1_rate = top1_hits / max(len(RETRIEVAL_RANKING), 1)
    avg_returned = total_returned / max(len(RETRIEVAL_RANKING), 1)
    for m in ranking_bad:
        r.fail(m)
    r.suite("排序 top1 命中率", top1_rate >= RETRIEVAL_MIN_TOP1,
            f"{top1_rate:.0%} ({top1_hits}/{len(RETRIEVAL_RANKING)})"
            f"，达标线 {RETRIEVAL_MIN_TOP1:.0%}")

    # 噪音指标：返回轮次数不能明显高于有重排时的水平
    ok_noise = avg_returned <= RETRIEVAL_MAX_AVG_RETURNED
    if not ok_noise:
        r.fail(f"平均返回 {avg_returned:.1f} 轮，超过上限 "
               f"{RETRIEVAL_MAX_AVG_RETURNED}（噪音过多）")
    r.suite("返回轮次数（噪音）", ok_noise, f"平均 {avg_returned:.1f} 轮")

    # --- 无关查询无结果 ---
    false_hits = []
    for query in RETRIEVAL_NEGATIVE:
        res = store.retrieve_turns("t", query, top_k=3)
        if res:
            false_hits.append(
                f"{query!r} 召回了 {len(res)} 轮（top: {res[0]['user'][:16]}）")
    for m in false_hits:
        r.fail(m)
    r.suite("无关查询无结果", len(false_hits) <= RETRIEVAL_MAX_FALSE_ANSWER,
            f"{len(RETRIEVAL_NEGATIVE)-len(false_hits)}"
            f"/{len(RETRIEVAL_NEGATIVE)} 无结果")

    # --- 返回整轮（父块完整性）---
    res = store.retrieve_turns("t", "循环依赖怎么处理", top_k=1)
    ok_full = False
    if res:
        top = res[0]
        ok_full = (
            bool(top["user"]) and bool(top["assistant"])
            and "【用户】" in top["rendered"]
            and "【助手】" in top["rendered"]
        )
        if not ok_full:
            r.fail(f"返回的不是完整轮次：{top['rendered'][:60]!r}")
    else:
        r.fail("'循环依赖怎么处理' 无结果，无法验证父块完整性")
    r.suite("返回完整问答对", ok_full)

    # --- 命中高亮（方案 B）---
    # 高亮必须落在**答案**段，不能落在问题上 ——
    # 用户重复问同一个问题时，把问题高亮给他看毫无意义。
    bad_hl = 0
    for query in ["JVM 调优要看什么", "循环依赖怎么处理", "工位在哪"]:
        res = store.retrieve_turns("t", query, top_k=1)
        if not res:
            bad_hl += 1
            r.fail(f"{query!r} 无结果，无法验证高亮")
            continue
        rendered = res[0]["rendered"]
        pos_mark = rendered.find("【重点】")
        pos_asst = rendered.find("【助手】")
        if pos_mark < 0:
            bad_hl += 1
            r.fail(f"{query!r} 没有高亮标记")
        elif pos_asst < 0 or pos_mark < pos_asst:
            bad_hl += 1
            r.fail(f"{query!r} 高亮落在了问题段（应落在答案段）")
    r.suite("命中高亮在答案段", bad_hl == 0, "3 条样本")

    # --- 命中应落在答案子块（守住 USER_CHILD_PENALTY）---
    # 用户的问题已经在对话历史里，检索它的价值低于检索答案。
    # 若去掉降权，查询与历史问题相同时会命中 user 子块（实测：
    # 「JVM 调优要看什么」从 assistant/9.00 变成 user/10.31）。
    # 高亮策略虽然能掩盖这个差别，但「命中字段」本身是错的。
    bad_field = 0
    for query in ["JVM 调优要看什么", "堆溢出怎么排查", "循环依赖怎么处理"]:
        res = store.retrieve_turns("t", query, top_k=1)
        if not res:
            bad_field += 1
            r.fail(f"{query!r} 无结果")
            continue
        field = res[0].get("matched_field")
        if field != "assistant":
            bad_field += 1
            r.fail(f"{query!r} 命中了 {field} 子块（应命中 assistant）")
    r.suite("命中落在答案子块", bad_field == 0, "3 条样本")

    # --- 检索结果不与热窗口重复 ---
    # 窗口里已有的轮次不应再出现在 Retrieved History 里。
    # 实测踩过：同一轮在「热窗口」和「检索结果」各出现一次。
    from context_manager import ContextManager

    class _Empty:
        def get(self, user_id, category=None):
            return []

    overlap_bad = 0
    for total, keep, query, note in RETRIEVAL_OVERLAP_CASES:
        st = ColdStore(os.path.join(tempfile.mkdtemp(), f"ov{total}{keep}.db"))
        hist = []
        for i in range(total):
            hist.append(HumanMessage(f"第{i}轮：{query}问题"))
            hist.append(AIMessage(f"第{i}轮回答：看 GC 日志。"))
        st.index_turns("t", hist)

        cm = ContextManager(keep_turns=keep)
        out = cm.prepare(hist, "u", _Empty(), thread_id="t", cold_store=st)
        hot = {str(m.content).strip() for m in out["messages"]
               if m.type == "human"}
        dup = [x for x in out["retrieved"] if x["user"].strip() in hot]
        if dup:
            overlap_bad += 1
            r.fail(f"{note}: {len(dup)} 轮与热窗口重复")
    r.suite("检索不与热窗口重复", overlap_bad == 0,
            f"{len(RETRIEVAL_OVERLAP_CASES)} 条样本")

    # --- 模糊但相关不应无结果 ---
    vague_bad = 0
    for query, note in RETRIEVAL_VAGUE_BUT_OK:
        res = store.retrieve_turns("t", query, top_k=3)
        if not res:
            vague_bad += 1
            r.fail(f"{note}: {query!r} 无结果")
    r.suite("模糊但相关有结果", vague_bad == 0,
            f"{len(RETRIEVAL_VAGUE_BUT_OK)} 条样本")

    # --- 冲突检测（子块级）---
    # 粒度是「子块」而不是消息/轮：一轮内可能同时含正反说法，
    # 用整轮去比会把它们混在一起，反而检测不出来。
    bad_conflict = 0
    for rows, query, expect, note in RETRIEVAL_CONFLICT_CASES:
        st = build_store(rows, f"c{abs(hash(query)) % 1000}")
        hits = st.retrieve_turns("t", query, top_k=4)
        total = sum(len(x.get("conflicts", [])) for x in hits)
        got = total > 0
        if got != expect:
            bad_conflict += 1
            want = "应检出" if expect else "不应检出"
            r.fail(f"{note}: {want}冲突，实际检出 {total} 组")
    r.suite("冲突检测", bad_conflict == 0,
            f"{len(RETRIEVAL_CONFLICT_CASES)} 条样本")

    # --- 降级：无向量时 BM25 仍工作 ---
    store._vec_ok = False
    res = store.retrieve_turns("t", "循环依赖怎么处理", top_k=4)
    kw_ok = any("循环依赖" in x["rendered"] or "三级缓存" in x["rendered"]
                for x in res)
    r.suite("向量不可用时降级到 BM25", kw_ok, f"命中 {len(res)} 轮")



