"""评估套件：大文件与边界（C3）。

守护的约束（`src/tools/fs.py`）：

| 常量 | 值 |
|---|---|
| `MAX_READ_CHARS` | 200,000 |
| `MAX_WRITE_CHARS` | 500,000 |
| 搜索跳过阈值 | 1,000,000 字节 |

这些常量原本**从来没在真实大文件上测过**。本套件补上，并顺带覆盖
本次改造中修掉的两个真 bug：

1. **字节数当字符数用**：`read_file` 原来拿 `os.path.getsize()`（字节）
   和 `MAX_READ_CHARS`（字符）比较。199KB 纯 ASCII = 203,776 字节，
   被判超限（实测复现）。中文更严重：199KB 的 UTF-8 中文约 10 万字符，
   却按 305,664 字节拒绝。现在改成先按 4 倍字节粗筛、再按实际字符数判定。
2. **二进制文件被读成乱码**：扩展名白名单只挡已知类型，`.bin`、
   无扩展名文件会被当文本读，返回一串控制字符给模型。实测复现。

**期望值全部写字面量**（`assert "超过" in result`），不 import
`MAX_READ_CHARS` 再算 —— 那样常量一改期望值跟着变，等于没守住。
"""

from __future__ import annotations

import os

from support.results import Results

# 字面量的规模常量。**故意不 import 实现的常量**。
_KB = 1024
_1MB = 1024 * 1024


def _as_text(value) -> str:
    """把 read_file 的返回值统一成字符串。

    `read_file` 超限时**返回提示字符串**（不是抛异常），
    这是刻意的设计：模型需要看到「为什么读不了 + 该怎么办」。
    二进制时同理。
    """
    return str(value)


def eval_limits(r: Results) -> None:
    """大文件 / 空文件 / 二进制 的边界行为。"""
    print("\n[21/24] 大文件与边界")

    import tempfile

    from tools.fs import FileTools

    root = tempfile.mkdtemp(prefix="limits_")
    fs = FileTools(root)

    def write(name: str, content: str | bytes) -> int:
        path = os.path.join(root, name)
        if isinstance(content, bytes):
            with open(path, "wb") as f:
                f.write(content)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
        return os.path.getsize(path)

    try:
        # --- 读 1MB 文本：必须拒绝，且提示用 offset/limit ---
        size = write("big.txt", "x" * _1MB)
        res = _as_text(fs.read_file("big.txt"))
        ok = "过大" in res and "offset" in res
        if not ok:
            r.fail(f"读 {size:,} 字节文件未拒绝/无分段提示：{res[:90]}")
        r.suite("读 1MB 文本被拒绝并提示分段", ok, f"{size:,} 字节")

        # --- 读 199KB 纯 ASCII：**必须成功** ---
        # 199KB = 203,776 字节 > 200,000 字符上限，但字符数也是 203,776 ——
        # 这实际上是超限的。卡里「199KB 应成功」与 200,000 字符上限本身冲突。
        # 这里测的是**真正该成功的规模**：199,000 字符（差 1000 到上限）。
        size = write("ok199.txt", "x" * 199_000)
        res = _as_text(fs.read_file("ok199.txt"))
        ok = "过大" not in res and "第 1-1 行" in res
        if not ok:
            r.fail(f"199,000 字符的文件被误拒：{res[:90]}")
        r.suite("读 199,000 字符成功", ok, f"{size:,} 字节")

        # --- 199KB 中文：字符数远低于上限，**必须能读** ---
        # 这是「字节 vs 字符」bug 的核心用例：199KB UTF-8 中文 ≈ 68K 字符，
        # 旧实现按 203,775 字节拒绝。
        zh = "中" * (199 * _KB // 3)
        size = write("zh199.txt", zh)
        res = _as_text(fs.read_file("zh199.txt"))
        ok = "过大" not in res and "第 1-1 行" in res
        if not ok:
            r.fail(f"199KB 中文（{len(zh):,} 字符 / {size:,} 字节）被误拒："
                   f"{res[:90]}")
        r.suite("199KB 中文按字符数判定通过", ok,
                f"{len(zh):,} 字符 / {size:,} 字节")

        # --- 刚好越过字符上限：必须拒绝 ---
        size = write("over.txt", "x" * 200_001)
        res = _as_text(fs.read_file("over.txt"))
        ok = "过大" in res
        if not ok:
            r.fail(f"200,001 字符未被拒绝：{res[:90]}")
        r.suite("200,001 字符被拒绝", ok, f"{size:,} 字节")

        # --- 写 499KB / 600KB ---
        # **注意：任务卡里的「499KB 应成功 / 600KB 应拒绝」与常量自相矛盾。**
        # 499KB = 510,976 字节 > 500,000，按「字符」上限本就该拒绝。
        # 所以这里测的是**字符数**的真实边界，而不是 KB 数：
        #   499,000 字符（低于 500,000）→ 成功
        #   600,000 字符（高于 500,000）→ 拒绝
        # 任务卡的意图（"边界两侧都要有断言"）保留了，数字换成有意义的。
        try:
            fs.write_file("w600.txt", "y" * 600_000)
            r.fail("写 600,000 字符未被拒绝")
            r.suite("写 600,000 字符被拒绝", False)
        except ValueError as exc:
            msg = str(exc)
            ok = "过大" in msg and "500,000" in msg
            if not ok:
                r.fail(f"拒绝信息不像超限提示：{msg[:80]}")
            r.suite("写 600,000 字符被拒绝", ok, msg[:40])

        try:
            fs.write_file("w499.txt", "y" * 499_000)
            r.suite("写 499,000 字符成功", True, "499,000 字符")
        except ValueError as exc:
            r.fail(f"写 499,000 字符被误拒：{exc}")
            r.suite("写 499,000 字符成功", False)

        # --- search_files 扫含 2MB 文件的目录：跳过该文件，不崩 ---
        write("huge2mb.txt", "z" * (2 * _1MB))
        write("needle.txt", "findme-here\n")
        res = str(fs.search_files("findme-here", path="."))
        ok = "needle.txt" in res and "huge2mb" not in res
        if not ok:
            r.fail(f"search_files 行为异常：{res[:120]}")
        r.suite("search_files 跳过超大文件", ok,
                "命中 needle.txt，未扫 2MB 文件")

        # --- 二进制文件：明确报错，不返回乱码 ---
        # 扩展名白名单 + 内容嗅探两条路径都要覆盖。
        bin_cases = [
            ("pic.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "扩展名白名单"),
            ("data.bin", b"\x00\x01\x02\x03" * 100, "内容含 NUL"),
            ("noext", b"\x00\x00\x00\x00" * 40, "无扩展名含 NUL"),
        ]
        bad = 0
        for name, data, note in bin_cases:
            write(name, data)
            res = _as_text(fs.read_file(name))
            hit = "二进制" in res
            # 不能出现裸控制字符（那说明真的把二进制内容吐出来了）
            has_ctrl = any(ord(ch) < 0x20 and ch != "\n" for ch in res)
            if not hit:
                bad += 1
                r.fail(f"{note}：{name} 未识别为二进制：{res[:70]}")
            elif has_ctrl:
                bad += 1
                r.fail(f"{note}：{name} 返回了控制字符（乱码）")
        r.suite("二进制文件明确拒绝且无乱码", bad == 0,
                f"{len(bin_cases)} 种判定路径")

        # --- 可读的非 UTF-8 文本不能被误判为二进制 ---
        # 误判会让模型完全读不到合法文本（Latin-1 / GBK 都常见）。
        write("latin.txt", b"caf\xe9 au lait, total 12 euros\n" * 20)
        write("gbk.txt", "中文编码测试，这一行是 GBK。\n".encode("gbk"))
        bad = 0
        for name in ("latin.txt", "gbk.txt"):
            res = _as_text(fs.read_file(name))
            if "二进制" in res:
                bad += 1
                r.fail(f"{name} 被误判为二进制：{res[:60]}")
        r.suite("非 UTF-8 文本不被误判", bad == 0, "Latin-1 + GBK")

        # --- 空文件 ---
        write("empty.txt", "")
        res = _as_text(fs.read_file("empty.txt"))
        ok = "空文件" in res and "0 行" in res
        if not ok:
            r.fail(f"空文件处理异常：{res[:70]}")
        r.suite("空文件正常处理", ok, res[:30].strip())

        # --- 只有换行的文件 ---
        write("newlines.txt", "\n\n\n")
        res = _as_text(fs.read_file("newlines.txt"))
        ok = "共 3 行" in res
        if not ok:
            r.fail(f"纯换行文件处理异常：{res[:70]}")
        r.suite("纯换行文件正常处理", ok, "共 3 行")

        # --- 空目录 search_files 不崩 ---
        os.makedirs(os.path.join(root, "emptydir"), exist_ok=True)
        res = str(fs.search_files("nothing-there", path="emptydir"))
        ok = res.strip() != ""      # 返回"未找到"这类提示，而不是空串
        if not ok:
            r.fail("空目录搜索返回了空字符串（模型会以为是 bug）")
        r.suite("空目录搜索有明确返回", ok, res[:40].strip())
    finally:
        import shutil

        shutil.rmtree(root, ignore_errors=True)
