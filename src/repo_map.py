"""生成项目骨架（repo map）：让模型先看到「项目长什么样」。

为什么需要
----------
现有的三个「找东西」工具都要求**先知道要找什么**：

    search_files  知道具体字符串
    glob_files    知道文件名模式
    search_code   能描述功能，但要建索引

但最常见的第一步是**「这个项目是干什么的、结构如何」**，此时什么都不知道。
只能靠 `list_files` 递归 + 一个个 `read_file`，既慢又费 token。

Cursor 的做法是维护一个 repo map：项目里所有符号（类/函数）的压缩视图，
按重要性排序后放进上下文。模型一眼就能看到骨架。

设计要点
--------
1. **Token 预算**：不能把整个项目倒出来。默认 4000 token，
   按「重要度」排序后截断。大项目会自动只留重要的。
2. **重要度怎么算**：被引用次数（谁调用了它）+ 文件大小惩罚。
   被引用多的符号更重要（比如 `ContextManager` 比 `_highlight` 重要）。
3. **按文件分组**：同一文件的符号放一起，模型能看出「哪些是同类」。
4. **不读全文**：只用 `ast` 提取签名和 docstring 首行，不读函数体。

与现有能力的关系
----------------
    repo_map     先看骨架（本模块）
    search_code  骨架里发现感兴趣的模块 → 语义搜细节
    read_file    读具体实现

三者是递进的，不是替代关系。
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field

# 默认 token 预算。约等于 4000 个 token ≈ 15000 字符。
# 为什么不给更多：骨架只是「导航」，细节应该用 read_file 按需读。
# 给太多会挤占真正的工作空间（热窗口是做任务用的，不是看目录用的）。
DEFAULT_TOKEN_BUDGET = 4000

# 粗估 token 用的字符比（中文约 1.5，代码约 3.5，这里取中间值）
CHARS_PER_TOKEN = 2.5

# 单文件符号上限：防止一个巨型文件占满预算
MAX_SYMBOLS_PER_FILE = 20

# 跳过的目录（与 code_index.SKIP_DIRS 保持一致）
SKIP_DIRS = {
    ".git", ".hg", ".svn",
    "venv", ".venv", "env", "node_modules",
    ".models", ".hf_home", ".agent_data", ".sandbox",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", ".idea", ".vscode",
    "tests", "test", "evals",
    # 第三方依赖的 vendored 副本。
    # 实测：项目根下多了一个带 vendor/pypdf 的子项目，
    # 71 个文件里大半是第三方代码，把核心类挤出了 token 预算，
    # 导致「骨架含核心类」断言失败。
    # vendor 和 node_modules 同性质：拉进来的依赖，不是本项目代码。
    "vendor", "third_party", "external",
}

# 单文件大小上限（超过不解析，避免卡住）
MAX_FILE_BYTES = 500_000

# 最多扫描多少文件（防止 monorepo 卡死）
MAX_FILES = 3000


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))


@dataclass
class Symbol:
    """一个符号（类 / 函数 / 方法）。"""

    name: str
    kind: str            # "class" / "function" / "method"
    line: int
    signature: str = ""
    doc: str = ""        # docstring 首行
    # 被引用次数（在项目内被提到多少次），用于排序
    refs: int = 0
    # 所属类（方法才有）
    parent: str = ""


@dataclass
class FileMap:
    """一个文件的符号列表。"""

    path: str            # 相对项目根
    lines: int = 0
    symbols: list[Symbol] = field(default_factory=list)


def _iter_py_files(root: str):
    """遍历 Python 文件，跳过黑名单目录。"""
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".")
        ]
        for name in filenames:
            if not name.endswith((".py", ".pyi")):
                continue
            full = os.path.join(dirpath, name)
            try:
                if os.path.getsize(full) > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            yield full
            count += 1
            if count >= MAX_FILES:
                return


def _extract_symbols(path: str, root: str) -> FileMap | None:
    """从一个文件里提取顶层符号。不读函数体，只拿签名和 docstring。"""
    try:
        src = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None

    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None

    rel = os.path.relpath(path, root).replace(os.sep, "/")
    fm = FileMap(path=rel, lines=src.count("\n") + 1)
    lines = src.splitlines()

    def _sig(node) -> str:
        """取签名行（可能跨行，取到冒号）。"""
        try:
            parts = []
            for i in range(node.lineno - 1,
                           min(node.lineno + 6, len(lines))):
                parts.append(lines[i].strip())
                if lines[i].rstrip().endswith(":"):
                    break
            return " ".join(parts)[:120]
        except Exception:  # noqa: BLE001
            return ""

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            doc = (ast.get_docstring(node) or "").splitlines()
            fm.symbols.append(Symbol(
                name=node.name, kind="class", line=node.lineno,
                signature=_sig(node),
                doc=doc[0].strip()[:80] if doc else "",
            ))
            # 方法也列出来（只列名字，不展开签名，省空间）
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fm.symbols.append(Symbol(
                        name=sub.name, kind="method", line=sub.lineno,
                        parent=node.name,
                    ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = (ast.get_docstring(node) or "").splitlines()
            fm.symbols.append(Symbol(
                name=node.name, kind="function", line=node.lineno,
                signature=_sig(node),
                doc=doc[0].strip()[:80] if doc else "",
            ))

    if not fm.symbols:
        return None
    return fm


def _count_refs(root: str, names: set[str]) -> dict[str, int]:
    """统计每个名字被**其他文件**引用了多少次。

    **三个坑，都是实测踩出来的：**

    一、不能用 `str.count(name)` 做子串计数。
       短名字会虚高：`git` 得 112 分（注释、路径、
       `git_status` / `git_commit` 里都有），
       而真正的核心类 `ContextManager` 只有 19 分。

    二、不能把**定义它的文件自己**算进去。
       `_truncate` 在自己文件里出现两次（定义 + 调用）就有 22 分，
       但它其实是内部辅助函数，不该排在 `ContextManager` 前面。

    三、**不能统计注释和文档字符串里的提及**。
       实测：`autopilot.py` 里 `git` 出现 20 次，绝大多数是
       「跑一条 git 命令」「只用 git 做回滚」这类说明文字 ——
       那不是「代码依赖它」，只是「在谈论它」。
       所以先用 tokenize 剥掉 STRING 和 COMMENT，只统计代码。

    定义位置的判定用 AST（`_extract_symbols` 已经拿到了），
    不用「文件里出现过」——那会把引用也当成定义。
    """
    import io
    import re
    import tokenize

    patterns = {
        n: re.compile(r"(?<![A-Za-z0-9_])" + re.escape(n)
                      + r"(?![A-Za-z0-9_])")
        for n in names
    }
    counts: dict[str, int] = {n: 0 for n in names}

    def _code_only(src: str) -> str:
        """剥掉注释和字符串字面量，只留代码。

        tokenize 对语法错误的文件会抛异常 —— 那种文件返回空串，
        宁可少算也不误算。
        """
        try:
            out: list[str] = []
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type in (tokenize.COMMENT, tokenize.STRING):
                    continue
                if tok.type in (tokenize.NEWLINE, tokenize.NL,
                                tokenize.INDENT, tokenize.DEDENT):
                    out.append("\n")
                    continue
                out.append(tok.string)
            return " ".join(out)
        except (tokenize.TokenError, IndentationError, SyntaxError):
            return ""

    for full in _iter_py_files(root):
        try:
            src = open(full, encoding="utf-8", errors="replace").read()
        except OSError:
            continue

        code = _code_only(src)
        if not code:
            continue

        # 这个文件里**定义了**哪些名字（用 AST，不是字符串匹配）
        defined_here: set[str] = set()
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError):
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                    defined_here.add(node.name)

        for name, pat in patterns.items():
            c = len(pat.findall(code))
            if not c:
                continue
            if name in defined_here:
                # 定义文件只记 1 次（证明它存在），不算自用
                counts[name] += 1
            else:
                # 其他文件：每次提及都算「被依赖」
                counts[name] += c
    return counts


def build_repo_map(root: str,
                   token_budget: int = DEFAULT_TOKEN_BUDGET,
                   focus: str = "") -> str:
    """生成项目骨架。

    Args:
        root: 项目根目录。
        token_budget: token 上限，超了就截断。
        focus: 可选的关注点关键词（如 "检索"、"缓存"）。
               给了就优先列出名字/文档里含这个词的符号。

    Returns:
        可以直接喂给模型的文本。空项目返回说明性文字。
    """
    root = os.path.realpath(root)

    # ① 收集所有文件的符号
    files: list[FileMap] = []
    for full in _iter_py_files(root):
        fm = _extract_symbols(full, root)
        if fm:
            files.append(fm)

    if not files:
        return "[repo map] 项目里没有可解析的 Python 文件。"

    # ② 统计引用次数，用于排序
    all_names = {s.name for f in files for s in f.symbols
                 if s.kind in ("class", "function")}
    refs = _count_refs(root, all_names)
    for f in files:
        for s in f.symbols:
            s.refs = refs.get(s.name, 0)

    # ③ 排序
    #
    # **不能只按「文件总引用数」排。**
    # 实测：`server.py` 有 1114 行、20 多个函数，总引用数最高，
    # 于是预算紧时它独占前排 —— 而 `_sse` / `_hint` 这种内部辅助
    # 实际并不重要，真正该先出现的 `ContextManager` / `ColdStore`
    # 反而被挤掉了。
    #
    # 改成：**每个文件按它最重要的那个符号来排**。
    # 一个文件里有核心类，整块就排在前面；只有杂项函数的文件自然靠后。
    def file_peak(fm: FileMap) -> int:
        if not fm.symbols:
            return 0
        return max((s.refs for s in fm.symbols
                    if s.kind in ("class", "function")), default=0)

    # 文件内也按引用数排序：重要的符号先出，预算紧时先保住它们
    for fm in files:
        fm.symbols.sort(
            key=lambda s: (s.kind == "method", -s.refs, s.line))

    files.sort(key=file_peak, reverse=True)

    # ④ 渲染，边渲染边算 token，超预算就停
    focus_lower = focus.strip().lower()
    out: list[str] = []
    used = 0
    shown_files = 0
    skipped_files = 0

    header = (f"[项目骨架] {len(files)} 个 Python 文件，"
              f"预算 {token_budget} token"
              + (f"，关注「{focus}」" if focus else ""))
    out.append(header)
    used += estimate_tokens(header)

    for fm in files:
        # 先尝试**展开**（文件路径 + 符号列表）
        lines = [f"\n{fm.path}  ({fm.lines} 行)"]
        for s in fm.symbols[:MAX_SYMBOLS_PER_FILE]:
            if s.kind == "method":
                # 方法只列名字，紧凑格式
                line = f"  · {s.parent}.{s.name}"
            else:
                line = f"  {s.kind} {s.name}"
                if s.doc:
                    line += f"  — {s.doc}"
            # 关注点命中：加标记，让模型一眼看到
            if focus_lower and (focus_lower in s.name.lower()
                                or focus_lower in s.doc.lower()):
                line = "★" + line
            lines.append(line)

        block = "\n".join(lines)
        cost = estimate_tokens(block)
        if used + cost <= token_budget:
            out.append(block)
            used += cost
            shown_files += 1
            continue

        # 预算不够展开：**退化成只列文件名 + 符号数**。
        #
        # 为什么要有这一级：预算紧时如果直接跳过，模型看到的
        # 骨架是不完整的 —— 它会以为项目里只有那几个文件。
        # 而「有哪些文件」这个信息本身就很便宜（一行一个），
        # 应该保住。细节按需 read_file 即可。
        brief = (f"\n{fm.path}  ({fm.lines} 行, "
                 f"{len(fm.symbols)} 个符号)")
        brief_cost = estimate_tokens(brief)
        if used + brief_cost <= token_budget:
            out.append(brief)
            used += brief_cost
            shown_files += 1
        else:
            skipped_files += 1

    if skipped_files:
        out.append(f"\n…还有 {skipped_files} 个文件因预算未列出。"
                   f"用 glob_files / search_files 定位具体文件。")

    out.append("\n提示：这是骨架（只有签名和文档首行）。"
               "看具体实现用 read_file，找具体代码用 search_code。")
    return "\n".join(out)


def repo_map_stats(root: str) -> dict:
    """统计信息，用于提示和排查。"""
    root = os.path.realpath(root)
    files = []
    for full in _iter_py_files(root):
        fm = _extract_symbols(full, root)
        if fm:
            files.append(fm)
    return {
        "files": len(files),
        "symbols": sum(len(f.symbols) for f in files),
        "lines": sum(f.lines for f in files),
    }
