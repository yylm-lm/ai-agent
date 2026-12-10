"""评估套件：错误路径（C5）。

守护的目标：**出错时要给用户可读、可行动、不泄漏密钥的错误**。

| 场景 | 期望 |
|---|---|
| base_url 指向不存在的地址 | 可读错误，不死循环重试 |
| API key 错误（401） | 提示「鉴权失败」，**不回显 key** |
| 请求超时 | 提示超时，**可重试** |
| 断网 / DNS 失败 | 可读错误 |
| 模型返回非法 JSON | 不崩，有降级 |

两条核心断言：
1. **错误信息里不能出现 `sk-` 开头的密钥**。上游网关确实会在错误
   消息里回显你提交的 key（实测 fake 服务模拟了这种响应）；
   服务端如果原样把 `detail` 传给前端，密钥就进了浏览器/截图/issue。
2. **可重试的错误必须标 `retriable`**，让前端能显示「重试」按钮 ——
   否则用户只能重新打一遍字。
"""

from __future__ import annotations

from support.results import Results


def _events_of(env, session_id: str, message: str) -> list[tuple[str, dict]]:
    """跑一轮对话，返回 (event, data) 列表。"""
    return env.chat(session_id, message)


def _kinds(events: list[tuple[str, dict]]) -> list[str]:
    return [k for k, _ in events]


def _errors(events: list[tuple[str, dict]]) -> list[dict]:
    return [d for k, d in events if k == "error"]


def eval_error_paths(r: Results) -> None:
    """错误路径：可读、可重试、不泄漏密钥。"""
    print("\n[22/24] 错误路径")

    from suites.desktop_app import DeskEnv

    # --- ① 401：鉴权失败，且不得回显 key ---
    env = DeskEnv()
    try:
        env.fake.push({"error": "401"})
        events = _events_of(env, "err-401", "触发鉴权错误")
        errs = _errors(events)

        ok_err = len(errs) == 1
        if not ok_err:
            r.fail(f"401 未产生单条 error 事件：{_kinds(events)}")

        msg = str((errs[0] if errs else {}).get("message") or "")
        detail = str((errs[0] if errs else {}).get("detail") or "")
        ok_auth = ("鉴权" in msg) or ("API key" in msg)
        if not ok_auth:
            r.fail(f"401 的错误信息不像鉴权失败：{msg[:80]}")
        r.suite("401 提示鉴权失败", ok_auth, msg[:40])

        # **最关键的一条**：上游回显了 sk-leaked...，前端不得看到它
        combined = msg + detail
        leaked = "sk-leaked" in combined
        if leaked:
            r.fail(f"错误信息泄漏了上游回显的密钥：{combined[:120]}")
        r.suite("401 不回显密钥", not leaked,
                "上游故意回显 sk-leaked…，服务端已脱敏")

        # 401 是**不可重试**：重试只会一直失败
        retriable = bool((errs[0] if errs else {}).get("retriable"))
        if retriable:
            r.fail("401 被标成可重试（重试也不会成功）")
        r.suite("401 不标可重试", not retriable)
    finally:
        env.stop()

    # --- ② 连接失败 / 网关错误：可读 + 可重试 ---
    # 注意：fake 服务注入 "connect" 时，客户端库可能先重试一次，
    # 第二次拿到的是网关错误而非纯粹的 Connection error。两者都属于
    # 「临时性上游问题」，用户该看到的都是可读提示 + 可重试。
    # 所以断言检查的是「可读且可重试」，而不是死磕某个具体措辞。
    env = DeskEnv()
    try:
        # **必须把脚本填满，不能只推 4 条。**
        #
        # fake 服务的取脚本逻辑是：脚本空了就返回 {} —— 也就是一个
        # 正常回复。原来的写法推 4 条 connect，靠「客户端重试次数恰好
        # 消耗完这 4 条、第 5 次拿到默认响应」才产生 error 事件。
        # 重试次数取决于客户端实现和机器速度：本地第 5 次落进 502 分支
        # （有 error），GitHub Actions 上却直接成功返回（没有 error），
        # 于是同一份代码在两个环境一个绿一个红。
        #
        # 填满脚本后，「这一轮一定会失败」变成确定性的，
        # 断言强度不变，只是不再依赖重试次数。
        for _ in range(50):
            env.fake.push({"error": "connect"})
        events = _events_of(env, "err-connect", "触发连接失败")
        errs = _errors(events)
        msg = str((errs[0] if errs else {}).get("message") or "")

        # 先确认「确实产生了 error 事件」。没有事件时下面的可读性断言
        # 只会打印空消息，看不出根因是「没报错」还是「报错了但不可读」。
        if not errs:
            r.fail(f"连接失败未产生 error 事件：{_kinds(events)}")

        # 可读 = 说清楚了「哪里出问题 + 下一步怎么做」，且不是我原来那种
        # 裸异常（`OpenAIAPIError: Error code: 502` 就没有任何中文解释）
        readable_markers = ("连不上", "连接", "网络", "网关", "重试", "超时")
        ok_readable = any(m in msg for m in readable_markers)
        bare_exception = msg.startswith(("OpenAIAPIError", "APIError", "Fake"))
        if not ok_readable or bare_exception:
            r.fail(f"连接失败的错误信息不可读：{msg[:80]}")
        r.suite("连接失败有可读提示", ok_readable and not bare_exception,
                msg[:40])

        retriable = bool((errs[0] if errs else {}).get("retriable"))
        if not retriable:
            r.fail("连接失败未标可重试（用户只能重打字）")
        r.suite("连接失败标可重试", retriable)
    finally:
        env.stop()

    # --- ③ 非法 JSON：不崩，有降级 ---
    env = DeskEnv()
    try:
        env.fake.push({"error": "bad_json"})
        events = _events_of(env, "err-badjson", "触发非法 JSON")
        kinds = _kinds(events)
        # 不能整轮直接崩成「无任何事件」；应当给出一条 error
        ok_no_crash = "error" in kinds or "done" in kinds
        if not ok_no_crash:
            r.fail(f"非法 JSON 让整轮无任何事件：{kinds}")
        r.suite("非法 JSON 不崩（有事件返回）", ok_no_crash, str(kinds[:4]))

        errs = _errors(events)
        if errs:
            msg = str(errs[0].get("message") or "")
            ok_msg = bool(msg.strip())
            if not ok_msg:
                r.fail("非法 JSON 的 error 消息为空")
            r.suite("非法 JSON 有错误消息", ok_msg, msg[:40])
    finally:
        env.stop()

    # --- ④ base_url 指向不存在的地址：快速失败，不死循环 ---
    env = DeskEnv()
    try:
        # 改指向一个必然拒绝连接的端口（本机未监听）
        import time

        import httpx

        bad = dict(env.settings)
        bad["base_url"] = "http://127.0.0.1:9"
        with httpx.Client(timeout=20.0) as c:
            c.put(env.url + "/api/settings", json=bad)
            t0 = time.time()
            events = _events_of(env, "err-badurl", "触发连不上的 base_url")
            elapsed = time.time() - t0
        errs = _errors(events)
        # 关键：不能在这里花掉几十秒反复重试
        ok_fast = elapsed < 25.0
        if not ok_fast:
            r.fail(f"指向无效地址时耗时 {elapsed:.1f} 秒（可能死循环重试）")
        r.suite("无效 base_url 快速失败", ok_fast, f"{elapsed:.1f}s")

        msg = str((errs[0] if errs else {}).get("message") or "")
        # 同 ②：无效地址可能表现为「连不上」或「网关 502」，两者都可接受，
        # 关键是**可读**且不是裸异常。
        readable_markers = ("连不上", "连接", "网络", "网关", "重试", "超时")
        ok_readable = any(m in msg for m in readable_markers) \
            and not msg.startswith(("OpenAIAPIError", "APIError", "Fake"))
        if not ok_readable:
            r.fail(f"无效 base_url 的错误不可读：{msg[:80]}")
        r.suite("无效 base_url 有可读提示", ok_readable, msg[:40])

        # 不得泄漏 key（这条路径也可能带上上游回显）
        combined = msg + str((errs[0] if errs else {}).get("detail") or "")
        leaked = "sk-" in combined and "sk-…" not in combined
        if leaked:
            r.fail(f"无效 base_url 错误泄漏了密钥：{combined[:100]}")
        r.suite("无效 base_url 不泄漏密钥", not leaked)

        # 恢复设置，避免影响后续套件
        with httpx.Client(timeout=20.0) as c:
            c.put(env.url + "/api/settings", json=env.settings)
    finally:
        env.stop()

    # --- ⑤ 脱敏函数本身：各种形态的 key 都要抹掉 ---
    # 这是上面几条的底层保障。单独测，因为错误路径难覆盖所有形态。
    import server as server_mod

    samples = [
        ("Invalid API key provided: sk-abcdef123456789", "sk-", False),
        ("Authorization: Bearer sk-proj-xyz123456789", "Bearer", False),
        ("header=Bearer abcdefghijklmnop", "abcdefghijklmnop", False),
        ("plain error without any key", "plain error", True),
    ]
    bad = 0
    for text, needle, want_keep in samples:
        redacted = server_mod._redact(text)
        if want_keep:
            if needle not in redacted:
                bad += 1
                r.fail(f"无关文本被误脱敏：{redacted[:60]}")
        else:
            if needle in redacted:
                bad += 1
                r.fail(f"密钥片段未被抹掉：{redacted[:60]}")
    r.suite("脱敏覆盖 sk- 与 Bearer", bad == 0, f"{len(samples)} 种形态")
