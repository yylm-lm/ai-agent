"""评估套件：设置兼容与升级路径（D1）。

任务卡的担心
------------
`_normalize()` 负责把旧 `settings.json` 补成当前 schema。但
「只补缺、不过滤多余」还是「会丢掉」从来没测过。将来真删字段时，
行为完全不可预测。

本套件把**三种情况的策略钉死**，并写明选择理由：

| 情况 | 策略 | 理由 |
|---|---|---|
| 旧配置**缺字段** | 补默认值 | 向前兼容，不能让用户重填 |
| 旧配置**多字段** | **丢弃** | 幂等：读一次再写回就收敛到当前 schema；保留会让配置变成黑盒 |
| 旧配置**类型错误** | 能转就转，转不了回退默认 | **绝不静默用错类型**（`bool("false")` 是 True 这类坑） |

期望值全部**写字面量**（`== 25` 而不是 `== DEFAULTS["max_tool_rounds"]`）——
否则常量一改，期望值跟着变，等于没守住。
"""

from __future__ import annotations

from support.results import Results


def eval_settings_compat(r: Results) -> None:
    """设置的三种兼容情况 + 版本锚点。"""
    print("\n[24/24] 设置兼容与升级")

    import app_settings

    # --- ① 缺字段 → 补默认 ---
    # 模拟一个「只有最早两个字段」的旧配置
    old = {"base_url": "https://old.example", "model": "old-model"}
    out = app_settings._normalize(old)
    bad = 0

    # 字面量：早期 DEFAULTS 的默认值就是这些
    if out.get("context_window") != 1048576:
        bad += 1
        r.fail(f"缺字段未补默认 context_window：{out.get('context_window')}")
    if out.get("enable_cold_store") is not True:
        bad += 1
        r.fail(f"缺字段未补默认 enable_cold_store："
               f"{out.get('enable_cold_store')}")
    if out.get("enable_rerank") is not False:
        bad += 1
        r.fail(f"缺字段未补默认 enable_rerank：{out.get('enable_rerank')}")
    if out.get("max_tool_rounds") != 25:
        bad += 1
        r.fail(f"缺字段未补默认 max_tool_rounds："
               f"{out.get('max_tool_rounds')}")
    r.suite("旧配置缺字段 → 补默认", bad == 0, "4 个字段")

    # 旧配置里的值不能被默认值覆盖
    ok_keep = out.get("base_url") == "https://old.example" and \
        out.get("model") == "old-model"
    if not ok_keep:
        r.fail(f"旧配置里已有的值被覆盖：{out.get('base_url')}")
    r.suite("已有值不被覆盖", ok_keep, "base_url / model 保留")

    # --- ② 多字段（DEFAULTS 里没有的）→ 丢弃 ---
    extra = {
        "base_url": "https://x.test", "model": "m",
        "unknown_key": "垃圾", "removed_field": 123,
        "api_key_v2": "sk-should-not-survive",
    }
    out = app_settings._normalize(extra)
    bad = 0
    # 字面量检查：这三个键都不该出现在结果里
    for key in ("unknown_key", "removed_field", "api_key_v2"):
        if key in out:
            bad += 1
            r.fail(f"未知字段 {key} 未被丢弃")
    r.suite("旧配置多字段 → 丢弃", bad == 0, "3 个未知字段")

    # 幂等性：把结果再 _normalize 一次，结果必须完全相同
    # 这是「丢弃策略」最重要的性质 —— 读一次写回就收敛
    twice = app_settings._normalize(out)
    ok_idem = twice == out
    if not ok_idem:
        r.fail("_normalize 不幂等：二次规整结果不同")
    r.suite("规整是幂等的（读回写就收敛）", ok_idem)

    # --- ③ 类型错误：能转就转，转不了回退，绝不静默用错 ---
    cases = [
        # (输入, 字段, 期望字面量, 说明)
        ({"max_tool_rounds": "25"}, "max_tool_rounds", 25, "字符串数字"),
        ({"max_tool_rounds": "abc"}, "max_tool_rounds", 25, "非数字→默认"),
        ({"max_tool_rounds": True}, "max_tool_rounds", 25, "bool 不当作 1"),
        ({"max_tool_rounds": 999}, "max_tool_rounds", 25, "越界→默认"),
        ({"max_tool_rounds": 0}, "max_tool_rounds", 25, "0→默认"),
        ({"context_window": "abc"}, "context_window", 1048576, "非数字→默认"),
        ({"context_window": 100}, "context_window", 1048576, "低于 8192→默认"),
        ({"context_window": 65536.7}, "context_window", 65536, "浮点截断"),
        ({"enable_rerank": "false"}, "enable_rerank", False, "字符串 false"),
        ({"enable_rerank": "true"}, "enable_rerank", True, "字符串 true"),
        ({"enable_rerank": "0"}, "enable_rerank", False, "字符串 0"),
        ({"enable_rerank": 0}, "enable_rerank", False, "整数 0"),
        ({"enable_rerank": None}, "enable_rerank", False, "None→默认"),
    ]
    bad = 0
    for payload, field, want, note in cases:
        got = app_settings._normalize(payload).get(field)
        if got != want:
            bad += 1
            r.fail(f"{note}：{field}={payload.get(field)!r} → {got!r}，"
                   f"期望 {want!r}")
    r.suite("类型错误有明确处理（13 条）", bad == 0, f"{len(cases)} 条样本")

    # --- ④ 关键坑：bool("false") 是 True ---
    # 单独拉一条出来，因为这是最容易静默出错的一类：
    # 用户把重排关掉，配置里存了字符串 "false"，重新加载却变成 True。
    got = app_settings._normalize({"enable_rerank": "false"})["enable_rerank"]
    ok = got is False
    if not ok:
        r.fail(f'字符串 "false" 被理解成 {got!r}（bool("false") 是 True）')
    r.suite('字符串 "false" 解析为 False', ok, "不是 True")

    # --- ⑤ settings_version 锚点 ---
    out = app_settings._normalize({})
    ok_ver = out.get("settings_version") == 2
    if not ok_ver:
        r.fail(f"新配置未写入当前版本：{out.get('settings_version')}")
    r.suite("新配置带 settings_version=2", ok_ver,
            str(out.get("settings_version")))

    # 旧配置（无版本字段）→ 补成当前版本，而不是留 0
    out_old = app_settings._normalize({"base_url": "https://x.test"})
    ok_old = out_old.get("settings_version") == 2
    if not ok_old:
        r.fail(f"无版本字段的旧配置未被升版："
               f"{out_old.get('settings_version')}")
    r.suite("旧配置升到当前版本", ok_old, "0 → 2")

    # 版本号不接受前端写入（EDITABLE 白名单里不能有它）
    ok_not_editable = "settings_version" not in app_settings.EDITABLE
    if not ok_not_editable:
        r.fail("settings_version 在 EDITABLE 里，前端可以伪造版本号")
    r.suite("settings_version 只由服务端维护", ok_not_editable)

    # --- ⑥ 损坏的配置文件不阻塞启动 ---
    # 这是 load() 的契约：JSON 坏了就用默认值，不能抛异常
    import json
    import os
    import tempfile

    tmp = tempfile.mkdtemp(prefix="badcfg_")
    orig = os.environ.get("AGENT_DATA_DIR")
    try:
        os.environ["AGENT_DATA_DIR"] = tmp
        path = os.path.join(tmp, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"broken": ')      # 故意不合法
        out = app_settings.load()        # 不得抛异常
        ok = isinstance(out, dict) and out.get("settings_version") == 2
        if not ok:
            r.fail(f"损坏的配置未回退默认：{out}")
        r.suite("损坏的配置不阻塞启动", ok, "回退默认值")
    except Exception as exc:  # noqa: BLE001
        r.fail(f"损坏的配置让 load() 抛异常：{type(exc).__name__}: {exc}")
        r.suite("损坏的配置不阻塞启动", False)
    finally:
        if orig is None:
            os.environ.pop("AGENT_DATA_DIR", None)
        else:
            os.environ["AGENT_DATA_DIR"] = orig
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
