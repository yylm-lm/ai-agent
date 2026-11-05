"""评估套件：eval_hot_window。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os

from support.results import Results
from data.cases import HOT_WINDOW_CASES

def eval_hot_window(r: Results) -> None:
    """热窗口的 token 预算（四条原则，见 ARCHITECTURE.md 7.4）。

    为什么不能按轮次：一轮里可能塞了 2600 字符的工具输出（655 tokens），
    也可能只有一句「好的」（8 tokens）。按轮次裁剪对两者一视同仁。
    """
    print("\n[11/18] 热窗口 token 预算")

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.messages.utils import count_tokens_approximately

    from context_manager import (
        HOT_WINDOW_TOKENS, MAX_SINGLE_MESSAGE_RATIO, ContextManager,
    )

    class _Empty:
        def get(self, user_id, category=None):
            return []

    # --- ① 按 token 预算从最新往回填 ---
    bad_budget = 0
    for budget, turns, note in HOT_WINDOW_CASES:
        cm = ContextManager(hot_window_tokens=budget)
        msgs = []
        for i in range(turns):
            msgs.append(HumanMessage(f"帮我改模块 {i} 的 auth 逻辑和 token 过期"))
            msgs.append(AIMessage(
                f"## 第 {i} 轮分析\n\n" + "需要检查文件与依赖关系。" * 30))
            msgs.append(ToolMessage(
                f"file {i}:\n" + "  const x = 1;\n" * 100,
                tool_call_id=f"t{i}"))
            msgs.append(AIMessage(
                f"## 第 {i} 轮修改\n\n" + "改成 24h，注意时区。" * 20))
            msgs.append(AIMessage("已完成。"))

        total = count_tokens_approximately(msgs)
        out = cm.prepare(msgs, "u", _Empty(), thread_id=f"hw{budget}")
        hw = out["hot_window"]

        if total <= budget:
            bad_budget += 1
            r.fail(f"{note}: 数据没超预算（{total} <= {budget}），样本无效")
            continue
        if hw["dropped"] <= 0:
            bad_budget += 1
            r.fail(f"{note}: 超预算但没裁剪")
            continue
        if hw["used_tokens"] > hw["budget"]:
            bad_budget += 1
            r.fail(f"{note}: 用量超预算 "
                   f"{hw['used_tokens']} > {hw['budget']}")
        # 最新一条必须保留，否则模型看不到当前问题
        if out["messages"] and str(out["messages"][-1].content) != str(
                msgs[-1].content):
            bad_budget += 1
            r.fail(f"{note}: 最新消息被裁掉")
    r.suite("按 token 预算裁剪", bad_budget == 0,
            f"{len(HOT_WINDOW_CASES)} 条样本")

    # --- ② 单条超预算时做片段选择（截断而非丢弃）---
    cm2 = ContextManager(hot_window_tokens=2000)
    huge = "超长工具输出内容。" * 3000
    msgs2 = [
        HumanMessage("看下这个文件"),
        ToolMessage(huge, tool_call_id="big"),
        AIMessage("看完了"),
    ]
    out2 = cm2.prepare(msgs2, "u", _Empty(), thread_id="trunc1")
    hw2 = out2["hot_window"]
    ok_trunc = (
        hw2["truncated"] >= 1
        and any(m.type == "tool" for m in out2["messages"])
        and any("已截断" in str(m.content) for m in out2["messages"])
    )
    if not ok_trunc:
        r.fail(f"单条超预算未正确截断：truncated={hw2['truncated']}")
    r.suite("单条超预算片段选择", ok_trunc,
            f"上限 {int(2000 * MAX_SINGLE_MESSAGE_RATIO)} tokens")

    # --- ④ 按消息类型分配权重 ---
    # 同样预算下，关键的早期用户问题应被保住。
    cm3 = ContextManager(hot_window_tokens=1500)
    msgs3 = [HumanMessage("关键需求：必须先改配置再改代码，不能颠倒")]
    msgs3.append(AIMessage("好的，我记下了。"))
    for i in range(30):
        msgs3.append(ToolMessage("大量日志输出\n" * 40, tool_call_id=f"l{i}"))
    msgs3.append(AIMessage("处理中"))
    out3 = cm3.prepare(msgs3, "u", _Empty(), thread_id="weight1")
    ok_weight = any("关键需求" in str(m.content) for m in out3["messages"])
    if not ok_weight:
        r.fail("关键用户问题被工具输出挤掉（权重未生效）")
    r.suite("按类型分配权重", ok_weight)

    # --- 未超预算时完整保留 ---
    small = [HumanMessage("你好"), AIMessage("你好，需要什么帮助？")]
    out4 = cm3.prepare(small, "u", _Empty(), thread_id="small1")
    ok_small = (len(out4["messages"]) == 2
                and out4["hot_window"]["dropped"] == 0)
    if not ok_small:
        r.fail(f"短对话被误裁：{len(out4['messages'])} 条")
    r.suite("未超预算不裁剪", ok_small)

    # --- ③ 滚动状态独立于窗口（窗口裁掉后仍在） ---
    import tempfile as _tf

    from rolling_state import RollingState, RollingStateStore, update_from_messages

    db = os.path.join(_tf.mkdtemp(), "hw_r.db")
    rs = RollingStateStore(db)
    st = RollingState(thread_id="hw")
    st.decisions.append({"text": "放弃方案A"})
    st.focus = "改配置"
    rs.save(st)

    cm5 = ContextManager(hot_window_tokens=50)  # 极小预算
    out5 = cm5.prepare([HumanMessage("继续")], "u", _Empty(),
                       thread_id="hw", rolling_state_store=rs)
    ok_resident = ("## Rolling State" in out5["system"]
                   and "放弃方案A" in out5["system"])
    if not ok_resident:
        r.fail("窗口裁到很小后，滚动状态没保住")
    r.suite("滚动状态独立于窗口", ok_resident)
    rs.close()

    # --- 常量必须从模型窗口推导，不能写死 ---
    #
    # 曾经写死 32,768（= 窗口的 3.1%），理由是「100 轮累计要发 247 万」——
    # 但那是**累计值**，用它论证「每轮只能发 3 万」是错的。
    # 后果：100 万 token 的窗口只用了 3.1%，读 4 个文件就满。
    #
    # 现在热窗口 = 窗口 × 80%（与压缩阈值对齐）：
    # 平时全给，接近上限才压缩 —— 这才是「到 80% 才压」的字面意思。
    from context_manager import (
        CONTEXT_WINDOW_TOKENS, MAX_SINGLE_MESSAGE_TOKENS,
        SUMMARIZE_AT_RATIO, SUMMARIZE_AT_TOKENS,
    )

    ok_const = (HOT_WINDOW_TOKENS == SUMMARIZE_AT_TOKENS
                == int(CONTEXT_WINDOW_TOKENS * SUMMARIZE_AT_RATIO))
    if not ok_const:
        r.fail(f"热窗口未与压缩阈值对齐：{HOT_WINDOW_TOKENS} vs "
               f"{SUMMARIZE_AT_TOKENS}")
    r.suite("热窗口 = 窗口×80%", ok_const, f"{HOT_WINDOW_TOKENS:,}")

    # 单条上限也必须从窗口推导，且要真的能约束住
    ok_cap = (0 < MAX_SINGLE_MESSAGE_TOKENS < HOT_WINDOW_TOKENS)
    if not ok_cap:
        r.fail(f"单条上限不合理：{MAX_SINGLE_MESSAGE_TOKENS}")
    r.suite("单条上限受约束", ok_cap, f"{MAX_SINGLE_MESSAGE_TOKENS:,}")

    # --- 主程序必须走 token 预算，不能退回按轮次 ---
    #
    # 实测踩过的真问题：`agent_mvp.py` 里曾经写着
    # `ContextManager(keep_turns=6, ...)`，那会走旧的按轮次分支，
    # **完全绕过 token 预算**。600 条消息的对话只保留 18 条（最近 6 轮），
    # 而不是按预算保留 560 条。
    #
    # 这条断言守住「主程序的 context_manager 不设 keep_turns」。
    import agent_mvp

    main_cm = agent_mvp.context_manager
    ok_main = (main_cm.keep_turns is None
               and main_cm.hot_window_tokens == HOT_WINDOW_TOKENS)
    if not ok_main:
        r.fail(f"主程序未走 token 预算：keep_turns={main_cm.keep_turns!r}，"
               f"hot_window_tokens={main_cm.hot_window_tokens}")
    r.suite("主程序走 token 预算", ok_main,
            f"keep_turns={main_cm.keep_turns!r}")



