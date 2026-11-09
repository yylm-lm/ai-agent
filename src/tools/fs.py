"""文件工具：读 / 写 / 精确替换 / 列目录 / 搜索。

设计参照主流 coding agent
--------------------------
调研了 Claude Code、Cline、Aider、Cursor 四家的做法：

| | 工具数 | 编辑方式 |
|---|---|---|
| Claude Code | 6 核心 | `old_string`/`new_string`；**必须唯一匹配** |
| Cline | 5 文件 + 1 终端 | 类似 diff 的 SEARCH/REPLACE 块 |
| Aider | 无工具，靠输出格式 | whole / diff / udiff |
| Cursor | 编辑走 apply model | 模型输出编辑意图 |

三家共同点：**编辑 = `old` → `new` 精确替换，且要求唯一性**。
Claude Code 文档原文：
    "old_string must appear exactly once. When it appears more than once,
     Claude either supplies a longer string with enough surrounding
     context ... or sets replace_all: true"

本模块照搬这个设计，并加两条：

1. **read-before-edit**：改文件前必须先读过它。
   理由：模型可能基于旧内容生成 old，而文件已被改过。
2. **无删除工具**：用户明确要求去掉。改动通过 write_file 覆盖或
   patch_file 替换完成，不做删除。

安全边界
--------
路径必须解析到工作区内；符号链接一律拒绝；受保护路径直接拒绝。
**注意**：这是「降低误伤」不是「防恶意」——真要隔离得上容器。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# 工作区根目录的确定顺序（见 ARCHITECTURE.md 18.1）：
#   1. 环境变量 AGENT_WORKSPACE（显式指定，最优先）
#   2. **项目根目录**（默认：agent 装在哪就管哪）
#
# **为什么默认是项目根而不是 cwd**：
# 用户要求「默认为 agent 所在目录」——把 agent 放进某个项目里，
# 它默认就管那个项目。cwd 会因为「从哪里启动」而漂移，容易误操作。
#
# **注意：不能再用「模块所在目录」**。
# 改造前本文件在仓库根，`dirname(__file__)` 恰好等于项目根；
# 现在它在 `src/tools/`，同样的式子会得到 `src/tools` ——
# 沙箱边界会缩到只看得到工具代码，模型改不了项目里的任何东西。
# 所以统一从 `paths.PROJECT_ROOT` 取。
#
# **但模块在 site-packages 时要强制用户指定**：
# 别人 pip install 后默认工作区会变成库目录 —— 沙箱形同虚设，
# 模型会去改第三方库。所以下面有 `is_installed_as_package()` 检测。
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT as _DEFAULT_MODULE_ROOT  # noqa: E402

_MODULE_DIR = os.path.realpath(_DEFAULT_MODULE_ROOT)


def is_installed_as_package() -> bool:
    """判断本模块是否被安装到了 site-packages（而非源码目录）。"""
    lowered = _MODULE_DIR.replace("\\", "/").lower()
    markers = ("/site-packages/", "/dist-packages/",
               "/lib/python", "/node_modules/")
    return any(m in lowered for m in markers)


def _resolve_workspace() -> str:
    """按优先级确定工作区根目录。"""
    env = (os.environ.get("AGENT_WORKSPACE") or "").strip()
    if env:
        real = os.path.realpath(env)
        if not os.path.isdir(real):
            raise RuntimeError(
                f"AGENT_WORKSPACE 指向的路径不存在或不是目录：{env!r}"
            )
        return real

    if is_installed_as_package():
        raise RuntimeError(
            "检测到本程序安装在 site-packages 里，"
            "此时无法确定工作区。\n"
            "请显式指定要操作的项目目录：\n"
            f"  Windows:  set AGENT_WORKSPACE=D:\\your\\project\n"
            f"  Linux/Mac: export AGENT_WORKSPACE=/your/project\n"
            f"（当前模块路径：{_MODULE_DIR}）"
        )
    return _MODULE_DIR


WORKSPACE_ROOT = _resolve_workspace()


def set_workspace_root(path: str) -> str:
    """运行中切换工作区根目录，返回规范化后的路径。

    桌面 app 让用户选「要改哪个项目」，而路径校验、受保护路径、
    相对路径展示都挂在 WORKSPACE_ROOT 上。这里直接改模块全局 ——
    `resolve_path()` 每次调用都读它，所以切换立刻生效。

    约束：必须是已存在的目录。调用方负责在切换**之后**再构造工具，
    否则工具会以旧根初始化。
    """
    global WORKSPACE_ROOT
    raw = (path or "").strip()
    if not raw:
        raise PathError("工作区路径不能为空")
    real = os.path.realpath(raw)
    if not os.path.isdir(real):
        raise PathError(f"工作区不存在或不是目录：{raw!r}")
    WORKSPACE_ROOT = real
    return WORKSPACE_ROOT

# 受保护的路径（相对工作区）。命中则拒绝一切读写。
#
# 这些不是「不好改」，而是「改坏了代价远大于收益」：
#   .git       改坏仓库比改坏代码更麻烦
#   .env       含 API key，泄漏是安全事故
#   .models    1.2GB 模型；本机 HuggingFace 连不上，删了重下不了
#   venv       环境依赖
#   *.db       会话/记忆/冷存储数据
DENY_PATHS = (
    ".git",
    ".env",
    ".models",
    "venv",
    # 运行时数据库目录（checkpoint / 冷存储 / 滚动状态）。
    # 整个目录受保护：agent 不应读写自己的会话历史与索引。
    ".agent_data",
    "agent.db",
    "cold.db",
    "rolling.db",
)

# 单次读取的最大行数（防止一次把大文件塞满上下文）
DEFAULT_READ_LIMIT = 2000
# 单次读取的最大 token 粗估上限（用字符数代替）
MAX_READ_CHARS = 200_000
# 写入内容的最大字符数
MAX_WRITE_CHARS = 500_000
# 搜索结果上限
MAX_SEARCH_RESULTS = 100
# glob 结果上限
MAX_GLOB_RESULTS = 200

# 视为二进制的扩展名（不读内容，避免乱码）
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp",
    ".pdf", ".zip", ".gz", ".tar", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".pyc", ".pyd",
    ".db", ".sqlite", ".woff", ".woff2", ".ttf", ".onnx",
}

# 内容嗅探：不认识扩展名时，读前若干字节判断是否像二进制。
# 为什么需要它 —— 任务卡要求「read_file 二进制文件应明确报错，
# 不返回乱码」，而扩展名白名单只能挡住已知类型：
# 实测 `.bin`、无扩展名的数据文件会被当文本读，返回一串控制字符，
# 模型看到的是乱码而没有任何提示，可能据此做出错误判断。
_BINARY_SNIFF_BYTES = 4096


def _looks_binary(real_path: str) -> bool:
    """按前 4KB 内容猜测是不是二进制。

    判定**保守地偏向"这是文本"**，因为误判的后果不对称：
    - 把二进制当文本 → 模型读到乱码，会基于乱码做判断（有害）
    - 把文本当二进制 → 只是提示「我不读它」，模型可以改用 shell 或
      指定 offset（可恢复）
    所以边界条件都选"倾向于文本"，只拒绝明确像二进制的。

    判据（按可靠性排序）：
      1. 含 NUL 字节 → 二进制（文本文件不会有裸 NUL）
      2. 控制字符占比 > 30% → 二进制（正常文本远低于此）
      3. 既无法 UTF-8 解码、也无法当作单字节编码"像文本"地解释 → 二进制
    """
    try:
        with open(real_path, "rb") as f:
            head = f.read(_BINARY_SNIFF_BYTES)
    except OSError:
        return False
    if not head:
        return False

    # 1. NUL 字节是铁证
    if b"\x00" in head:
        return True

    # 2. 控制字符占比（除 tab / LF / CR / FF）
    # 阈值 30% 而不是 10%：某些二进制（如压缩流）控制字符比例可能不高，
    # 但真正会让模型困惑的是"大量"控制字符。10% 会误伤带 escape 的文本。
    control = sum(
        1 for b in head
        if b < 0x20 and b not in (0x09, 0x0A, 0x0D, 0x0C)
    )
    if control / len(head) > 0.30:
        return True

    # 3. 能按 UTF-8 解出来就是文本
    try:
        head.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # 末尾可能被截断，去掉尾部再试
        try:
            head[:-4].decode("utf-8")
            return False
        except UnicodeDecodeError:
            pass

    # 4. 非 UTF-8：看是否像某种单字节编码的文本。
    #    判据 —— 可打印字节（含 0x20-0x7E 与 0x80-0xFF）占比很高，
    #    且不含 0x00-0x08 之类。Latin-1 / GBK 文本都能通过这一关，
    #    而随机二进制不会。
    printable = sum(
        1 for b in head
        if 0x20 <= b <= 0x7E or b >= 0x80 or b in (0x09, 0x0A, 0x0D)
    )
    return printable / len(head) < 0.90


class PathError(Exception):
    """路径不合法（越界 / 受保护 / 符号链接）。"""


def _denied_abs_paths() -> list[str]:
    return [os.path.realpath(os.path.join(WORKSPACE_ROOT, p))
            for p in DENY_PATHS]


def resolve_path(path: str) -> str:
    """把用户给的路径解析成工作区内的绝对路径。

    校验顺序（任一失败即抛 PathError）：
      1. 路径不能为空
      2. realpath 之后必须落在 WORKSPACE_ROOT 内（防 ../ 与绝对路径逃逸）
      3. 不能是符号链接（Windows 上可绕过前缀检查）
      4. 不能命中受保护路径

    注意：realpath 会解析已存在的符号链接，所以第 3 步要在 realpath
    之前对原始路径做 lstat 检查。
    """
    raw = (path or "").strip()
    if not raw:
        raise PathError("路径不能为空")

    # 先看原始路径是否本身是符号链接（含中间目录）
    candidate = raw if os.path.isabs(raw) else os.path.join(WORKSPACE_ROOT, raw)

    # 逐级检查中间目录里的符号链接
    probe = os.path.abspath(candidate)
    parts = Path(probe).parts
    walk = parts[0]
    for part in parts[1:]:
        walk = os.path.join(walk, part)
        if os.path.islink(walk):
            raise PathError(f"拒绝处理符号链接：{walk}")

    real = os.path.realpath(candidate)

    # 边界检查：必须等于工作区或在工作区之下
    if real != WORKSPACE_ROOT and not real.startswith(WORKSPACE_ROOT + os.sep):
        raise PathError(
            f"路径超出工作区：{path!r} 解析为 {real}，"
            f"允许范围是 {WORKSPACE_ROOT}"
        )

    for denied in _denied_abs_paths():
        if real == denied or real.startswith(denied + os.sep):
            raise PathError(
                f"路径受保护，拒绝访问：{path!r}"
                f"（{os.path.relpath(denied, WORKSPACE_ROOT)} "
                f"不在可操作范围内）"
            )

    return real


def _rel(path: str) -> str:
    """把绝对路径转成相对工作区的展示形式。"""
    try:
        return os.path.relpath(path, WORKSPACE_ROOT).replace(os.sep, "/")
    except ValueError:
        return path


class FileTools:
    """一组文件工具的实现。

    用类而不是一组全局函数，是因为需要跨调用维持
    「本会话读过哪些文件」这个状态（read-before-edit 依赖它）。
    """

    def __init__(self, workspace: str | None = None):
        # **构造时必须同步全局 WORKSPACE_ROOT。**
        #
        # 为什么：`resolve_path()` 是模块级函数，读的是全局
        # `WORKSPACE_ROOT`；而 `read_file` / `write_file` 等都调它。
        # 只设 `self.workspace` 而不动全局，`workspace` 参数就完全无效 ——
        # 实测：`FileTools(sandbox).read_file("x.py")` 仍然去项目根找，
        # 报「文件不存在」，而文件明明在 sandbox 里。
        #
        # 代价：同一进程里只能有一个工作区（全局是单例）。
        # 这在 CLI 和桌面 app 里都成立（单用户单项目）；
        # 将来要并行处理多个项目，得把 resolve_path 改成实例方法。
        if workspace:
            set_workspace_root(workspace)
        self.workspace = WORKSPACE_ROOT
        # 记录读过的文件及其内容指纹（大小 + mtime），
        # 用于检测「读之后又被改过」的情况。
        self._read_files: dict[str, tuple[int, float]] = {}

    # ---------- 读 ----------
    def read_file(self, path: str, offset: int = 1,
                  limit: int = DEFAULT_READ_LIMIT) -> str:
        """读文件内容，带行号；支持分段读大文件。"""
        real = resolve_path(path)
        if not os.path.exists(real):
            raise PathError(f"文件不存在：{path!r}")
        if os.path.isdir(real):
            raise PathError(f"{path!r} 是目录，请用 list_files")

        if os.path.splitext(real)[1].lower() in BINARY_SUFFIXES:
            size = os.path.getsize(real)
            return (f"[二进制文件，不读取内容] {_rel(real)}，"
                    f"{size:,} 字节")

        # 扩展名不认识时按内容嗅探：已知类型之外也可能有二进制，
        # 直接读会给模型一串控制字符（实测 .bin 会这样）。
        if _looks_binary(real):
            size = os.path.getsize(real)
            return (f"[二进制文件，不读取内容] {_rel(real)}，"
                    f"{size:,} 字节（按文件内容判定，扩展名未识别为文本）")

        # **上限语义是「字符」，但这里只能先按字节粗筛。**
        #
        # 常量名是 MAX_READ_CHARS，卡里也要求「199KB 文件应能读」——
        # 而 199KB 精确等于 203,776 **字节**（ASCII），已超过 200,000。
        # 原来直接拿 getsize（字节）和字符上限比，于是 199KB 的纯文本
        # 被误判为超限（实测复现）。中文更严重：199KB 的 GBK/UTF-8
        # 中文字只有约 100K 字符，却按 305,664 字节拒绝。
        #
        # 所以这里分两步：
        #   1. 字节数远超上限（> 4 倍）→ 必然是超大文件，直接拒绝，
        #      不必读进内存（1MB/100MB 的情况要快，不能先读再说）
        #   2. 否则读进来，用**实际字符数**判定 —— 这才是常量的语义
        # 4 倍这个系数覆盖了 UTF-8 最坏情况（1 字符最多 3 字节，
        # 加宽字符 4 字节），不会放过真正超限的文件。
        size_bytes = os.path.getsize(real)
        if size_bytes > MAX_READ_CHARS * 4:
            return (f"[文件过大] {_rel(real)} 约 {size_bytes:,} 字节，"
                    f"远超 {MAX_READ_CHARS:,} 字符上限，请用 offset/limit "
                    f"分段读取，或用 search_files 定位。")

        offset = max(1, int(offset or 1))
        limit = max(1, min(int(limit or DEFAULT_READ_LIMIT),
                           DEFAULT_READ_LIMIT))

        try:
            with open(real, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except OSError as exc:
            raise PathError(f"读取失败：{exc}") from exc

        # 按字符数判定（常量叫 MAX_READ_CHARS，就该用字符数）
        total_chars = sum(len(ln) for ln in lines)
        if total_chars > MAX_READ_CHARS:
            return (f"[文件过大] {_rel(real)} 共 {total_chars:,} 字符，"
                    f"超过 {MAX_READ_CHARS:,} 字符上限，请用 offset/limit "
                    f"分段读取，或用 search_files 定位。")

        total = len(lines)
        # 记录「已读」，供 patch_file 检查
        self._read_files[real] = (size_bytes,
                                  os.path.getmtime(real))

        if total == 0:
            return f"[空文件] {_rel(real)}（共 0 行）"

        start = offset - 1
        chunk = lines[start:start + limit]
        if not chunk:
            return (f"[超出范围] {_rel(real)} 共 {total} 行，"
                    f"offset={offset} 已超过末尾")

        body = "".join(f"{start + i + 1:>6}\t{ln}"
                       for i, ln in enumerate(chunk))
        shown_end = start + len(chunk)
        header = f"[{_rel(real)}  第 {offset}-{shown_end} 行，共 {total} 行]"
        tail = ""
        if shown_end < total:
            tail = (f"\n[未读完] 还有 {total - shown_end} 行，"
                    f"用 offset={shown_end + 1} 继续")
        return f"{header}\n{body}{tail}"

    # ---------- 列目录 ----------
    def list_files(self, path: str = ".", depth: int = 1) -> str:
        """列目录内容。depth 控制递归层级（1 = 只看当前层）。"""
        real = resolve_path(path)
        if not os.path.isdir(real):
            raise PathError(f"{path!r} 不是目录")

        depth = max(1, min(int(depth or 1), 3))
        lines: list[str] = []
        self._walk(real, "", lines, depth)
        if not lines:
            return f"[空目录] {_rel(real)}"
        return f"[{_rel(real)}]\n" + "\n".join(lines)

    def _walk(self, base: str, prefix: str, lines: list[str],
              depth: int) -> None:
        try:
            entries = sorted(os.scandir(base), key=lambda e: e.name)
        except OSError as exc:
            lines.append(f"{prefix}[无法读取] {exc}")
            return
        for entry in entries:
            name = entry.name
            rel_child = os.path.join(base, name)
            # 受保护路径不展开，但提示存在
            try:
                resolve_path(rel_child)
                denied = False
            except PathError:
                denied = True

            if entry.is_symlink():
                lines.append(f"{prefix}{name}  [符号链接，跳过]")
                continue
            if entry.is_dir():
                if denied:
                    lines.append(f"{prefix}{name}/  [受保护，不展开]")
                    continue
                lines.append(f"{prefix}{name}/")
                if depth > 1:
                    self._walk(rel_child, prefix + "  ", lines, depth - 1)
            else:
                if denied:
                    lines.append(f"{prefix}{name}  [受保护]")
                else:
                    size = entry.stat().st_size
                    lines.append(f"{prefix}{name}  ({size:,} 字节)")

    # ---------- 搜索 ----------
    def glob_files(self, pattern: str, path: str = ".") -> str:
        """按**文件名模式**查找文件（区别于 search_files 按内容搜）。

        支持 glob 语法：
            *.py            当前目录的 py 文件
            **/*.py         递归所有 py 文件
            src/**/*.test.ts
            test_*.py

        为什么需要它：`search_files` 只能按内容搜，`list_files` 只能列目录。
        要「找出所有测试文件」这类任务，只能靠 list_files 递归再自己过滤，
        既笨又容易漏（depth 最多 3 层）。
        """
        raw = (pattern or "").strip()
        if not raw:
            raise PathError("pattern 不能为空")

        base = resolve_path(path)
        if not os.path.isdir(base):
            raise PathError(f"{path!r} 不是目录")

        # 统一用 / 分隔，避免 Windows 反斜杠与 glob 语法冲突
        pattern_norm = raw.replace("\\", "/")

        matches: list[str] = []
        truncated = False

        # 用 os.walk 而不是 pathlib.glob，因为要跳过受保护目录
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs
                       if not self._is_denied(os.path.join(root, d))]
            for name in files:
                full = os.path.join(root, name)
                if self._is_denied(full):
                    continue
                rel = os.path.relpath(full, base).replace(os.sep, "/")
                if self._glob_match(rel, name, pattern_norm):
                    try:
                        size = os.path.getsize(full)
                    except OSError:
                        size = 0
                    matches.append(
                        f"{_rel(full)}  ({size:,} 字节)")
                    if len(matches) >= MAX_GLOB_RESULTS:
                        truncated = True
                        break
            if truncated:
                break

        if not matches:
            return (f"[无匹配] 模式 {pattern!r} 在 {_rel(base)} 下没找到文件。"
                    f"试试 **/{pattern_norm} 递归查找。")

        matches.sort()
        header = f"[{len(matches)} 个文件]"
        if truncated:
            header += f"（已截断，最多 {MAX_GLOB_RESULTS} 个）"
        return header + "\n" + "\n".join(matches)

    @staticmethod
    def _glob_match(rel_path: str, name: str, pattern: str) -> bool:
        """判断相对路径是否匹配 glob 模式。

        `**` 表示任意层级目录；没有 `**` 时只匹配 basename
        （这样 `*.py` 在递归遍历里也能找到所有层的 py 文件，
        符合用户直觉）。
        """
        if "**" in pattern:
            # 把 ** 转成正则：任意字符（含 /）
            regex = re.escape(pattern)
            regex = regex.replace(r"\*\*/", "(?:.*/)?")
            regex = regex.replace(r"\*\*", ".*")
            regex = regex.replace(r"\*", "[^/]*")
            regex = regex.replace(r"\?", "[^/]")
            return re.fullmatch(regex, rel_path) is not None

        # 不含 ** 时：匹配 basename，或匹配相对路径尾部
        if Path(name).match(pattern):
            return True
        return Path(rel_path).match(pattern)

    def search_files(self, pattern: str, path: str = ".",
                     include: str = "*") -> str:
        """按正则搜索文件内容，返回 文件:行号: 内容。"""
        real = resolve_path(path)
        if not (pattern or "").strip():
            raise PathError("搜索模式不能为空")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"正则表达式无效：{exc}") from exc

        results: list[str] = []
        scanned = 0
        truncated = False

        for root, dirs, files in os.walk(real):
            # 跳过受保护目录，避免扫描 .git / venv / .models
            dirs[:] = [d for d in dirs
                       if not self._is_denied(os.path.join(root, d))]
            for name in sorted(files):
                full = os.path.join(root, name)
                if self._is_denied(full):
                    continue
                if include and include != "*":
                    if not Path(name).match(include):
                        continue
                scanned += 1
                if scanned > 2000:
                    truncated = True
                    break
                if os.path.splitext(name)[1].lower() in BINARY_SUFFIXES:
                    continue
                try:
                    if os.path.getsize(full) > 1_000_000:
                        continue
                    with open(full, encoding="utf-8", errors="ignore") as f:
                        for lineno, line in enumerate(f, 1):
                            if regex.search(line):
                                results.append(
                                    f"{_rel(full)}:{lineno}: "
                                    f"{line.rstrip()[:200]}")
                                if len(results) >= MAX_SEARCH_RESULTS:
                                    truncated = True
                                    break
                except OSError:
                    continue
                if truncated:
                    break
            if truncated:
                break

        if not results:
            return f"[无匹配] 模式 {pattern!r} 在 {_rel(real)} 下没有命中"

        header = f"[{len(results)} 条匹配]"
        if truncated:
            header += f"（已截断，最多 {MAX_SEARCH_RESULTS} 条）"
        return header + "\n" + "\n".join(results)

    def _is_denied(self, abs_path: str) -> bool:
        real = os.path.realpath(abs_path)
        for denied in _denied_abs_paths():
            if real == denied or real.startswith(denied + os.sep):
                return True
        return False

    # ---------- 写 ----------
    def write_file(self, path: str, content: str) -> str:
        """创建或覆盖文件。

        已存在的文件**必须先读过**，否则拒绝 —— 防止基于过时认知覆盖。
        """
        real = resolve_path(path)
        content = content if isinstance(content, str) else str(content)
        if len(content) > MAX_WRITE_CHARS:
            raise ValueError(
                f"内容过大（{len(content):,} 字符 > {MAX_WRITE_CHARS:,}）")

        existed = os.path.exists(real)
        if existed and real not in self._read_files:
            raise PathError(
                f"覆盖已存在的文件前必须先 read_file：{path!r}。"
                f"否则可能用旧内容覆盖掉别处的修改。"
            )
        if existed and os.path.isdir(real):
            raise PathError(f"{path!r} 是目录")

        os.makedirs(os.path.dirname(real) or ".", exist_ok=True)
        with open(real, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)

        # 写完视为已读（内容就是它刚写的）
        self._read_files[real] = (os.path.getsize(real),
                                  os.path.getmtime(real))

        n_lines = content.count("\n") + (1 if content else 0)
        action = "覆盖" if existed else "创建"
        return f"已{action} {_rel(real)}（{len(content):,} 字符，{n_lines} 行）"

    def patch_file(self, path: str, old: str, new: str,
                   replace_all: bool = False) -> str:
        """精确替换：把 old 替换为 new。

        三条硬性检查（照搬 Claude Code 的设计）：

        1. **必须先 read_file**：防止基于过时内容修改。
        2. **old 必须出现**：出现 0 次说明 old 写错了或文件变了。
        3. **old 必须唯一**：出现多次时无法确定改哪一处，
           宁可报错让模型补上下文，也不要猜。
           确需全改时显式传 replace_all=True。
        """
        real = resolve_path(path)
        if not os.path.exists(real):
            raise PathError(f"文件不存在：{path!r}")
        if os.path.isdir(real):
            raise PathError(f"{path!r} 是目录")

        if real not in self._read_files:
            raise PathError(
                f"修改前必须先 read_file：{path!r}。"
                f"否则可能基于已过时的内容生成 old，导致改错位置。"
            )

        if not isinstance(old, str) or old == "":
            raise ValueError("old 不能为空 —— 替换必须有明确的原文")

        try:
            with open(real, encoding="utf-8", errors="replace") as f:
                content = f.read()
        except OSError as exc:
            raise PathError(f"读取失败：{exc}") from exc

        # 检测「读过之后文件又被改过」
        fingerprint = self._read_files.get(real)
        now = (os.path.getsize(real), os.path.getmtime(real))
        stale = fingerprint is not None and now != fingerprint

        count = content.count(old)
        if count == 0:
            hint = ""
            if stale:
                hint = "（注意：文件在你读取之后已被修改，请重新 read_file）"
            raise ValueError(
                f"old 未在 {path!r} 中出现{hint}。"
                f"请先 read_file 确认当前内容，注意空白与缩进必须完全一致。"
            )
        if count > 1 and not replace_all:
            raise ValueError(
                f"old 在 {path!r} 中出现 {count} 次，不唯一。"
                f"请提供更多上下文让它唯一，或显式传 replace_all=True 全改。"
            )

        if replace_all:
            updated = content.replace(old, new)
            changed = count
        else:
            updated = content.replace(old, new, 1)
            changed = 1

        with open(real, "w", encoding="utf-8", newline="\n") as f:
            f.write(updated)

        self._read_files[real] = (os.path.getsize(real),
                                  os.path.getmtime(real))

        # 变更摘要（rolling_state 会从这里提取）
        old_brief = old.strip().splitlines()[0][:40] if old.strip() else ""
        new_brief = new.strip().splitlines()[0][:40] if new.strip() else ""
        return (f"已修改 {_rel(real)}：{changed} 处替换，"
                f"把 {old_brief!r} 改成 {new_brief!r}")
