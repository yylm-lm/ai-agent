"""评估套件：eval_compression_quality。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from support.results import Results
from data.cases import COMPRESSION_QUALITY_PLANTS

def eval_compression_quality(r: Results) -> None:
    """压缩的**质量**：摘要有没有抓住要点（不只是机制对不对）。

    机制层测的是「压没压、阈值对不对」；这里测的是更贵的问题。
    做法：历史里预埋关键事实 → 触发压缩 → 检查摘要是否保留。

    **必须用「关键词组」匹配，不能用原样字符串**。实测教训：
      预埋 "用户要求所有回答用中文"
      摘要写成 "所有回答需使用中文"    ← 语义相同，字符串对不上
    原样匹配会把 6/6 误判成 3/6。

    本套件分两层：
      - 埋点可检出性（离线）：用一个「保留了埋点」的摘要器，
        确认这套检测本身有效；再用一个「丢埋点」的摘要器，确认能失败。
      - 结构正确性（离线）：压缩确已发生、埋点确已离开热窗口。
    真实模型的质量由 verify 脚本单独跑（需要 API）。
    """
    print("\n[5/24] 压缩质量")

    from langchain_core.messages import AIMessage, HumanMessage

    from context_manager import ContextManager

    PLANT_TEXT = (
        "记录如下：\n"
        "- 数据库连接串是 postgres://db.internal:5432/prod\n"
        "- 密码存在 Vault，路径 secret/db\n"
        "- 连接池最大连接数 200\n"
        "- 用户要求所有回答用中文\n"
        "- 排查结论：确认是 GC 问题，不是连接池\n"
        "- 还需要补 JVM 参数文档"
    )

    def build_history():
        hist = [
            HumanMessage("帮我梳理下生产环境配置"),
            AIMessage(PLANT_TEXT),
        ]
        for i in range(12):
            hist.append(HumanMessage(f"第{i}个问题：这个接口怎么优化"))
            hist.append(AIMessage(f"第{i}个回答：可以加缓存，减少重复查询。"))
        return hist

    def detects(summary: str) -> list[str]:
        """返回没有被摘要保留的埋点组名。"""
        low = summary.lower()
        missing = []
        for name, groups, _ in COMPRESSION_QUALITY_PLANTS:
            if not all(any(tok in low for tok in group) for group in groups):
                missing.append(name)
        return missing

    history = build_history()

    # --- 基线：一个「保留全部埋点」的摘要器，必须被判定为无缺失 ---
    def good_summarizer(messages, previous=""):
        return (
            "生产环境：连接串 postgres://db.internal:5432/prod，"
            "Vault 路径 secret/db，连接池上限 200；"
            "回答一律用中文；结论是 GC 问题而非连接池；"
            "待办：补 JVM 参数文档。"
        )

    cm = ContextManager(summarize_at_tokens=200, summarize_keep_turns=2)
    view = cm.build_view(history, thread_id="cq1", summarize=good_summarizer)

    ok_compressed = view["compressed"]
    if not ok_compressed:
        r.fail("质量样本未触发压缩，无法验证")
    r.suite("质量样本确实压缩", ok_compressed)

    # 埋点必须已离开热窗口，否则测的不是「摘要保住了什么」
    hot = " ".join(str(m.content) for m in view["messages"])
    ok_outside = "postgres://db.internal" not in hot
    if not ok_outside:
        r.fail("埋点仍在热窗口内，样本无效")
    r.suite("埋点已离开热窗口", ok_outside)

    missing_good = detects(view["summary"])
    ok_detect = not missing_good
    if not ok_detect:
        r.fail(f"好摘要仍被判缺失：{missing_good}")
    r.suite("埋点检测有效（好摘要 0 缺失）", ok_detect,
            f"{len(COMPRESSION_QUALITY_PLANTS)} 个埋点")

    # --- 反证：一个丢掉埋点的摘要器，必须被判定为有缺失 ---
    def lossy_summarizer(messages, previous=""):
        return "讨论了生产环境配置和几个接口的优化。"

    view2 = cm.build_view(history, thread_id="cq2", summarize=lossy_summarizer)
    missing_bad = detects(view2["summary"])
    ok_control = len(missing_bad) == len(COMPRESSION_QUALITY_PLANTS)
    if not ok_control:
        r.fail(f"反证失败：丢埋点的摘要只检出 {len(missing_bad)}/"
               f"{len(COMPRESSION_QUALITY_PLANTS)} 个缺失 —— "
               f"说明检测太松，好摘要那条也可能是假通过")
    r.suite("反证：丢埋点必被检出", ok_control,
            f"检出 {len(missing_bad)} 个缺失")

    # --- 「措辞改写」不能靠关键词判定，这里显式记录这个边界 ---
    #
    # 一开始我本想断言「换个说法但语义不变 → 不应判缺失」。实测证明
    # 这条在离线层**做不到**：关键词检测分不清「改写了措辞」和
    # 「丢了事实」。
    #
    #   原埋点：连接池最大连接数 200
    #   改写：  连接数目上限二百        ← 语义相同，关键词全无
    #
    # 所以本套件只保证「关键词仍在」这个**下界**：
    # 关键词都不在了，事实大概率也没了；反之不成立。
    # 真正的语义级质量必须用真模型跑（见 verify_summary_quality.py）。
    #
    # 这里把边界固化成一条断言，防止将来有人误以为这个套件能测语义。
    def semantic_reword(messages, previous=""):
        return "数据库入口 db.internal 的 5432 端口指向 prod 库；凭据托管于 Vault，路径 secret/db；连接数目上限二百；中文作答；结论定性为垃圾回收而非连接数目不足；遗留：Java 参数说明。"

    view_reword = cm.build_view(history, thread_id="cq_reword",
                                summarize=semantic_reword)
    # 这正是关键词层的已知局限：语义等价但被判缺失。
    reword_missing = detects(view_reword["summary"])
    ok_limit = len(reword_missing) > 0
    if not ok_limit:
        r.fail("关键词层居然判定「改写」为无缺失 —— 若真如此，"
               "说明 detects 太松，好摘要那条可能也是假通过")
    r.suite("关键词层测不了语义改写（已知边界）", ok_limit,
            f"改写后被判缺失 {len(reword_missing)} 个")

    # --- 增量压缩：旧摘要的事实不能丢 ---
    # 第二次压缩只喂新消息，previous 里带着旧摘要。
    # 若实现没把 previous 传进来，早期事实就会消失。
    #
    # 注意：摘要器必须**依赖 previous**，否则测不出问题。
    # 第一版写成 `previous or <默认串>`，previous 丢了也会走默认串，
    # 于是「破坏 previous 传递」这条反证测不出来（实测踩过）。
    seen_previous = {"value": None}
    # 第一次压缩时 previous 为空，摘要器要从**当前消息里**提取埋点；
    # 第二次压缩时 previous 已有摘要，应基于它增量合并。
    # 若实现丢了 previous，第二次就会重新从「新消息」里提取 -> 埋点丢失。
    def incremental(messages, previous=""):
        seen_previous["value"] = previous
        if previous:
            return previous + " 另有接口优化讨论：加缓存。"
        return (
            "生产环境：连接串 postgres://db.internal:5432/prod，"
            "Vault 路径 secret/db，连接池上限 200；"
            "回答一律用中文；结论是 GC 问题而非连接池；"
            "待办：补 JVM 参数文档。"
        )

    cm4 = ContextManager(summarize_at_tokens=100, summarize_keep_turns=2)
    v4a = cm4.build_view(history, thread_id="cq4", summarize=incremental)
    first_summary = v4a["summary"]
    extra = list(history) + [
        HumanMessage("再问一个"), AIMessage("再答一个。" * 30)]
    v4b = cm4.build_view(extra, thread_id="cq4", summarize=incremental)

    ok_incr = not detects(v4b["summary"])
    if not ok_incr:
        r.fail(f"增量压缩后早期事实丢失：{detects(v4b['summary'])}")
    r.suite("增量压缩不丢早期事实", ok_incr)

    # 直接断言 previous 被传入：第二次压缩必须收到第一次的摘要。
    ok_prev = (bool(seen_previous["value"])
               and first_summary[:20] in str(seen_previous["value"]))
    if not ok_prev:
        r.fail("第二次压缩没有收到 previous（第一次摘要），"
               f"实收 {str(seen_previous['value'])[:40]!r}")
    r.suite("增量压缩传入 previous", ok_prev)

    # **关键**：第二次摘要必须是「旧摘要 + 新内容」的拼接。
    #
    # 只断言「埋点还在」不够：若实现没传 previous，摘要器会重新从
    # 新消息里生成一份，埋点可能仍在，断言照样通过 —— 这是实测踩过的
    # 假保护。所以这里直接检查摘要以第一次的内容开头。
    ok_append = str(v4b["summary"]).startswith(first_summary[:30])
    if not ok_append:
        r.fail("第二次摘要没有基于第一次（不是增量拼接），"
               f"实际开头 {str(v4b['summary'])[:40]!r}")
    r.suite("增量摘要基于旧摘要拼接", ok_append)

    # --- 摘要不得原样照抄整段对话（压缩要真的压缩）---
    ok_shorter = len(view["summary"]) < len(PLANT_TEXT) * 2
    if not ok_shorter:
        r.fail(f"摘要未压缩：{len(view['summary'])} 字符")
    r.suite("摘要确实变短", ok_shorter,
            f"{len(view['summary'])} 字符")


# ---------------------------------------------------------------------------
# 套件 5：混合检索（冷存储 + 语义）

