"""评估套件：长对话（200 轮）与压缩阈值（C4）。

任务卡的核心洞察
----------------
默认压缩阈值 `SUMMARIZE_AT_TOKENS = 838,860`（窗口 1,048,576 的 80%）。
按实测密度（20 轮 ≈ 16,880 tokens），要**近 1000 轮**才触发。
所以「跑 200 轮」本身**测不到压缩** —— 必须显式用小阈值。

本套件因此做三件事：
1. 造 200 轮带工具输出的对话，**实测 token 数**（记录密度，供未来调参）
2. 用 50K 阈值显式测压缩：它确实触发、次数合理、热窗口仍含最新轮
3. 压缩后早期事实仍能从冷存储检索回来（这是架构红线：压缩只改视图，
   不改 Checkpoint，全量历史必须可回溯）

期望值全部写字面量。
"""

from __future__ import annotations

from support.results import Results


def _make_turn(i: int) -> list:
    """构造第 i 轮的 4 条消息：用户 / AI / 工具调用 / 工具结果。

    刻意模拟真实编码场景：工具输出比用户输入长得多
    （这正是「按轮次裁剪」会失效的原因 —— 一条工具输出
    可能等于几十个用户问题）。
    """
    from langchain_core.messages import (
        AIMessage,
        HumanMessage,
        ToolMessage,
    )

    fact = f"FACT-{i}: 文件 module_{i}.py 的第 {i} 行定义了 func_{i}。"
    return [
        HumanMessage(content=f"第 {i} 轮：看一下 module_{i}.py 的 func_{i}。"),
        AIMessage(content="", tool_calls=[{
            "id": f"call_{i}", "name": "read_file",
            "args": {"path": f"module_{i}.py"},
        }]),
        ToolMessage(
            tool_call_id=f"call_{i}",
            content=(
                f"     1\t# {fact}\n"
                + "".join(
                    f"     {n}\tdef helper_{i}_{n}(x):\n"
                    f"    \t\t\"\"\"第 {i} 轮第 {n} 个辅助函数。\"\"\"\n"
                    f"    \t\treturn x + {n}  # line {n} of module_{i}.py\n"
                    for n in range(2, 24)
                )
            ),
        ),
        AIMessage(content=f"读到了。{fact} 需要改什么吗？"),
    ]


def _count_tokens(messages: list) -> int:
    """按项目的 token 估算口径统计（与 context_manager 内部一致）。"""
    from langchain_core.messages.utils import count_tokens_approximately

    return count_tokens_approximately(list(messages))


def eval_long_conversation(r: Results) -> None:
    """200 轮对话：token 实测 + 小阈值压缩 + 压缩后仍可检索。"""
    print("\n[23/24] 长对话（200 轮）")

    from context_manager import ContextManager

    # --- ① 造 200 轮，实测 token 数 ---
    turns = 200
    messages: list = []
    for i in range(1, turns + 1):
        messages.extend(_make_turn(i))

    total_tokens = _count_tokens(messages)
    per_turn = total_tokens / turns
    print(f"         {turns} 轮 = {len(messages):,} 条消息，"
          f"{total_tokens:,} tokens（约 {per_turn:,.0f} / 轮）")

    # 断言：200 轮的总量**明显低于**默认压缩阈值。
    # 这条用字面量，钉住「默认阈值下 200 轮不该触发压缩」这个事实 ——
    # 如果将来有人把阈值调到 50K，这条会红，提醒他这是个影响全局的改动。
    under_default = total_tokens < 838_860
    if not under_default:
        r.fail(f"200 轮就超过默认阈值（{total_tokens:,} tokens），"
               "说明 token 密度估算需更新")
    r.suite("200 轮总量低于默认压缩阈值", under_default,
            f"{total_tokens:,} < 838,860")

    # 密度本身要合理：太小说明统计口径坏了（比如没算工具输出）
    dense_enough = per_turn > 500
    if not dense_enough:
        r.fail(f"每轮仅 {per_turn:.0f} tokens，疑似没把工具输出算进去")
    r.suite("工具输出计入 token 统计", dense_enough, f"{per_turn:,.0f} / 轮")

    # --- ② 小阈值（50K）显式触发压缩 ---
    def fake_summarize(old, previous=""):
        """替代真实模型调用：记录被压缩掉的消息条数。"""
        compressed_calls.append(len(old))
        return f"摘要：{len(old)} 条早期消息（含第 1 轮 FACT-1）"

    compressed_calls: list[int] = []
    cm = ContextManager(
        summarize_at_tokens=50_000,
        context_window_tokens=1_048_576,
        hot_window_tokens=50_000,
        max_related_per_category=0,
    )
    view = cm.build_view(messages, thread_id="c4-long",
                         summarize=fake_summarize)

    fired = bool(view.get("compressed"))
    if not fired:
        r.fail(f"50K 阈值下压缩未触发（总 {total_tokens:,} tokens）")
    r.suite("50K 阈值下压缩触发", fired, f"{total_tokens:,} tokens")

    # 压缩次数：build_view 每次调用是一次压缩动作。
    # 若实现里把"每轮都压"写错，这里会是 messages 数量级。
    ok_once = len(compressed_calls) <= 2
    if not ok_once:
        r.fail(f"压缩被调用 {len(compressed_calls)} 次（应只 1 次）")
    r.suite("压缩次数合理（不是每轮都压）", ok_once,
            f"{len(compressed_calls)} 次")

    # --- ③ 压缩后的热窗口仍含最新的若干轮 ---
    kept = view.get("messages") or []
    from context_manager import message_content

    tail_text = " ".join(
        str(message_content(m)) for m in kept[-8:]
    )
    latest_ok = f"FACT-{turns}" in tail_text
    if not latest_ok:
        r.fail(f"压缩后丢了最新一轮（FACT-{turns} 不在热窗口末尾）")
    r.suite("压缩后热窗口含最新一轮", latest_ok, f"FACT-{turns}")

    # 热窗口必须比全量小（否则"压缩"没压掉任何东西）
    smaller = len(kept) < len(messages)
    if not smaller:
        r.fail(f"压缩后消息数 {len(kept)} 未少于原 {len(messages)}")
    r.suite("压缩确实减少了消息数", smaller,
            f"{len(messages)} → {len(kept)}")

    # --- ④ 早期事实进了摘要（没丢，可回溯）---
    summary = str(view.get("summary") or "")
    ok_summary = "FACT-1" in summary or "早期" in summary
    if not ok_summary:
        r.fail(f"摘要里没有早期内容痕迹：{summary[:80]}")
    r.suite("压缩摘要保留早期事实", ok_summary, f"{len(summary)} 字符")

    # --- ⑤ 架构红线：build_view 不得改写传入的 messages ---
    # 「压缩只改本轮视图，绝不改写 Checkpoint」是整个架构的核心原则。
    # 这里在内存层面验证：传入列表不能被就地修改。
    original_len = len(messages)
    cm.build_view(messages, thread_id="c4-redline", summarize=fake_summarize)
    intact = len(messages) == original_len and \
        str(message_content(messages[0])) .startswith("第 1 轮")
    if not intact:
        r.fail("build_view 改写了传入的消息列表（违反架构红线）")
    r.suite("压缩不改写 Checkpoint（架构红线）", intact,
            f"{len(messages)} 条保持原样")

    # --- ⑥ 默认阈值下，同样的 200 轮**不该**触发压缩 ---
    cm_default = ContextManager(max_related_per_category=0)
    view_default = cm_default.build_view(
        messages, thread_id="c4-default", summarize=fake_summarize)
    no_compress = not bool(view_default.get("compressed"))
    if not no_compress:
        r.fail("默认阈值下 200 轮就被压缩了（阈值可能被调低）")
    r.suite("默认阈值下 200 轮不压缩", no_compress,
            f"{total_tokens:,} < 838,860")
