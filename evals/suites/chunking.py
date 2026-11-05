"""评估套件：eval_chunking。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

from support.results import Results

def eval_chunking(r: Results) -> None:
    """父子块切分：按 Markdown 结构切、超长降级、语境前缀、代码保护。

    切分单元是**语义块**（标题+内容），不是句子。
    实测教训：一条 1501 字符的技术回答按句切分得到 36 块，
    其中 28% 是「## 3. 定位对象」这类单独无意义的标题。
    改按结构切后降到 6 块，每块自带上下文。
    """
    print("\n[7/19] 分块与高亮")

    from chunking import (
        CONTEXT_PREFIX, MAX_CHILD_TOKENS, _highlight, build_turn,
        estimate_tokens, split_children,
    )

    # --- 结构优先：标题与内容合为一块 ---
    md = ("开头介绍。\n\n## 1. 第一点\n\n这是第一点的内容。\n\n"
          "## 2. 第二点\n\n这是第二点的内容。\n")
    kids_md = split_children(md, "assistant")
    ok_md = (
        len(kids_md) == 3
        and any("## 1. 第一点" in k.text and "这是第一点的内容" in k.text
                for k in kids_md)
    )
    if not ok_md:
        r.fail(f"标题未与内容合并：{len(kids_md)} 块")
    r.suite("按结构切分（标题+内容）", ok_md, f"{len(kids_md)} 块")

    # --- 超长降级：块内按空行继续切 ---
    long_para = "这是很长的段落内容，" * 60
    big = f"## 超长章节\n\n{long_para}\n\n{long_para}\n"
    kids_big = split_children(big, "assistant")
    ok_big = (
        len(kids_big) > 1
        and all(estimate_tokens(k.text) <= MAX_CHILD_TOKENS * 1.2
                for k in kids_big)
    )
    if not ok_big:
        r.fail(f"超长块未正确降级：{len(kids_big)} 块，"
               f"最大 {max((estimate_tokens(k.text) for k in kids_big), default=0)} tokens")
    r.suite("超长降级切分", ok_big, f"{len(kids_big)} 块")

    # --- 语境前缀：降级块带所属标题 ---
    need_prefix = [k for k in kids_big
                   if k.degraded and not k.text.lstrip().startswith("#")]
    ok_prefix = bool(need_prefix) and all(
        CONTEXT_PREFIX.format(heading="超长章节").split("】")[0] in k.text
        for k in need_prefix)
    if not ok_prefix:
        r.fail(f"降级块缺语境前缀：{len(need_prefix)} 个需要前缀")
    r.suite("语境前缀", ok_prefix, f"{len(need_prefix)} 块")

    # --- 代码围栏整体保留 ---
    code = "先看这段：\n```java\npublic class A {\n  int x;\n}\n```\n然后再分析。"
    kids = split_children(code, "assistant")
    fence_count = sum(1 for c in kids if "```" in c.text)
    ok_code = fence_count == 1 and any(
        "```java" in c.text and "}" in c.text for c in kids)
    if not ok_code:
        r.fail(f"代码块被切碎：{fence_count} 块含围栏")
    r.suite("代码块整块保留", ok_code, f"{fence_count} 块含围栏")

    # --- 行内代码/命令行不被切断 ---
    # 实测踩过：`-Xlog:gc*:file=gc.log:time,uptime,level,tags` 被逗号
    # 切成 'uptime' / 'level' 这类碎片。
    cmd = ("## 参数说明\n\n数据来源："
           "`-Xlog:gc*:file=gc.log:time,uptime,level,tags`（JDK9+）。"
           + "补充说明。" * 80)
    kids_cmd = split_children(cmd, "assistant")
    full = " ".join(k.text for k in kids_cmd)
    ok_cmd = ("`-Xlog:gc*:file=gc.log:time,uptime,level,tags`" in full
              and not any(k.text.strip() in ("uptime", "level", "tags")
                          for k in kids_cmd))
    if not ok_cmd:
        r.fail("命令行被切断")
    r.suite("命令行不被切断", ok_cmd, f"{len(kids_cmd)} 块")

    # --- 表格整体保留 ---
    table = ("## 对比\n\n| 操作 | 耗时 |\n|---|---|\n| 内存 | 100ns |\n"
             "| 磁盘 | 100μs |\n\n结论如上。")
    kids_tb = split_children(table, "assistant")
    ok_tb = any("| 操作 | 耗时 |" in k.text and "| 磁盘 |" in k.text
                for k in kids_tb)
    if not ok_tb:
        r.fail("表格被切碎")
    r.suite("表格整体保留", ok_tb, f"{len(kids_tb)} 块")

    # --- 无标点文本仍可检索 ---
    kids2 = split_children("堆内存和 GC 日志", "assistant")
    ok_np = len(kids2) == 1 and kids2[0].text == "堆内存和 GC 日志"
    if not ok_np:
        r.fail(f"无标点文本切分异常：{[c.text for c in kids2]}")
    r.suite("无标点文本作为单块", ok_np)

    # --- 高亮区间合并 ---
    out = _highlight("abcdefghij", [(2, 5), (4, 7)])
    ok_hl = out.count("【重点】") == 1
    if not ok_hl:
        r.fail(f"重叠区间重复标记：{out}")
    r.suite("高亮重叠区间合并", ok_hl, out)



