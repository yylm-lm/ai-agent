"""按**语法结构**切分代码，供代码库语义检索使用。

为什么需要
----------
对话索引（`chunking.py`）按 Markdown 结构切分，那是对**自然语言**有效的办法。
代码不一样：它的语义单元是**函数和类**，不是段落。

如果按行数或空行切代码，会出现两种坏情况：
  - 一个函数被切成两半，两半都召不回来（各自语义都不完整）
  - 切在函数中间，模型看到半截代码，误以为那就是全部

所以这里用 `ast` 按语法节点切：父块 = 整个函数/类，
子块 = 函数内的逻辑段（仅当函数超长时才切）。

与对话索引的映射关系
--------------------
| 层 | 对话（chunking.py） | 代码（本模块） |
|---|---|---|
| 父块 | 一整轮问答 | 一整个函数 / 类 |
| 子块 | Markdown 语义段 | 函数内的语句组 |
| 返回 | 整轮 + 高亮 | 整个函数 + 行号 |

为什么只支持 Python
------------------
项目主体是 Python，`ast` 是标准库、零依赖、行号精确。
支持多语言要引入 tree-sitter（编译依赖 + 几十 MB），
在当前收益下不值得 —— 需要时再加。
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field

# 单个代码块（子块）的 token 上限。
#
# 与 chunking.MAX_CHILD_TOKENS 取同一个量级，原因相同：
# 太大 → 检索时被长文本稀释；太小 → 语义不完整。
MAX_CHUNK_TOKENS = 512

# 粗估 token 用的字符/token 比。中文约 1.5，代码约 3.5
# （代码里 ASCII 多、缩进多，token 密度低）。
CHARS_PER_TOKEN_CODE = 3.5

# 单文件大小上限：超过就不切（避免一个 10MB 的生成文件拖垮索引）。
MAX_FILE_BYTES = 500_000

# 支持的扩展名 → 语言名。
_LANG_BY_EXT = {
    ".py": "python",
    ".pyi": "python",
}


def estimate_tokens(text: str) -> int:
    """粗估 token 数。只用于决定要不要切分，不需要精确。"""
    return max(1, int(len(text or "") / CHARS_PER_TOKEN_CODE))


@dataclass
class CodeChunk:
    """代码子块：一个逻辑段。"""

    text: str
    start_line: int          # 1-based，含
    end_line: int            # 1-based，含
    kind: str = "block"      # "body" / "block"
    # 所属单元的限定名（如 "ColdStore.retrieve_turns"），
    # 用作语境前缀，避免子块脱离上下文后语义丢失。
    owner: str = ""


@dataclass
class CodeUnit:
    """代码父块：整个函数或类。"""

    name: str
    kind: str                # "function" / "class" / "method" / "module"
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    chunks: list[CodeChunk] = field(default_factory=list)
    # 缩进层级，用于展示
    depth: int = 0

    @property
    def qualified_name(self) -> str:
        return self.name

    def render(self) -> str:
        """渲染成给模型看的文本（带行号）。"""
        head = f"{self.kind} {self.name}  第 {self.start_line}-{self.end_line} 行"
        return head


def detect_language(path: str) -> str:
    """按扩展名判断语言；未知返回空串。"""
    ext = os.path.splitext(path or "")[1].lower()
    return _LANG_BY_EXT.get(ext, "")


def _first_line_signature(source: str, node: ast.AST) -> str:
    """取函数/类的签名行（到冒号为止，跨行时合并）。"""
    try:
        lines = source.splitlines()
        start = node.lineno - 1
        # 签名可能跨多行：往下找到含 ":" 的行
        parts: list[str] = []
        for i in range(start, min(start + 8, len(lines))):
            line = lines[i]
            parts.append(line.strip())
            if line.rstrip().endswith(":"):
                break
        return " ".join(parts)[:300]
    except Exception:  # noqa: BLE001
        return ""


def _split_body_chunks(source: str, node: ast.AST,
                       owner: str) -> list[CodeChunk]:
    """把超长函数体切成逻辑段。

    切分粒度是**顶层语句**（body 的直接子节点），
    这样不会切在表达式中间。相邻的小语句会被合并到 <= MAX_CHUNK_TOKENS。
    """
    body = getattr(node, "body", None) or []
    if not body:
        return []

    lines = source.splitlines()
    chunks: list[CodeChunk] = []
    group: list[ast.AST] = []
    group_tokens = 0

    def flush() -> None:
        nonlocal group, group_tokens
        if not group:
            return
        s = group[0].lineno
        e = group[-1].end_lineno or group[-1].lineno
        text = "\n".join(lines[s - 1:e])
        chunks.append(CodeChunk(
            text=text, start_line=s, end_line=e,
            kind="block", owner=owner,
        ))
        group = []
        group_tokens = 0

    for stmt in body:
        s = stmt.lineno
        e = stmt.end_lineno or stmt.lineno
        seg = "\n".join(lines[s - 1:e])
        t = estimate_tokens(seg)

        # 单条语句就超限：自己成块，不再合并
        if t > MAX_CHUNK_TOKENS:
            flush()
            chunks.append(CodeChunk(
                text=seg, start_line=s, end_line=e,
                kind="block", owner=owner,
            ))
            continue

        if group_tokens + t > MAX_CHUNK_TOKENS:
            flush()
        group.append(stmt)
        group_tokens += t

    flush()
    return chunks


def _unit_from_node(source: str, node: ast.AST,
                    kind: str, depth: int = 0) -> CodeUnit:
    """把 ast 节点转成 CodeUnit。"""
    name = getattr(node, "name", "<anonymous>")
    start = node.lineno
    end = node.end_lineno or node.lineno
    sig = _first_line_signature(source, node)
    doc = ast.get_docstring(node) or ""

    unit = CodeUnit(
        name=name, kind=kind, start_line=start, end_line=end,
        signature=sig, docstring=doc, depth=depth,
    )

    lines = source.splitlines()
    whole = "\n".join(lines[start - 1:end])

    # 不超长：整个函数作为**唯一**子块（检索粒度 = 返回粒度）
    if estimate_tokens(whole) <= MAX_CHUNK_TOKENS:
        unit.chunks.append(CodeChunk(
            text=whole, start_line=start, end_line=end,
            kind="body", owner=name,
        ))
        return unit

    # 超长：按顶层语句切
    chunks = _split_body_chunks(source, node, name)
    if chunks:
        unit.chunks.extend(chunks)
    else:
        unit.chunks.append(CodeChunk(
            text=whole, start_line=start, end_line=end,
            kind="body", owner=name,
        ))
    return unit


def split_code(source: str, language: str = "python") -> list[CodeUnit]:
    """把源码切成代码单元。

    规则：
      1. 每个顶层函数/类一个 unit
      2. 类里的方法**也单独成 unit**（它们常被独立检索到）
      3. 模块级代码（import、常量）合成一个 "module" unit
      4. 语法错误 → 返回 []，不抛异常

    Returns:
        CodeUnit 列表，按 start_line 升序。
    """
    if not (source or "").strip():
        return []
    if language and language != "python":
        return []

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        # 语法错误的文件不能崩：索引一个坏文件不该让整个流程停下
        return []

    lines = source.splitlines()
    units: list[CodeUnit] = []

    # 模块级代码：第一行到第一个函数/类之前
    top_defs = [n for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef))]
    module_end = (top_defs[0].lineno - 1) if top_defs else len(lines)
    if module_end >= 1:
        seg = "\n".join(lines[:module_end])
        if seg.strip():
            units.append(CodeUnit(
                name="<module>", kind="module",
                start_line=1, end_line=module_end,
                signature="", docstring=ast.get_docstring(tree) or "",
                chunks=[CodeChunk(text=seg, start_line=1,
                                  end_line=module_end, kind="body",
                                  owner="<module>")]
                if estimate_tokens(seg) <= MAX_CHUNK_TOKENS
                else _split_module_chunks(source, tree, module_end),
            ))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            units.append(_unit_from_node(source, node, "function"))
        elif isinstance(node, ast.ClassDef):
            units.append(_unit_from_node(source, node, "class"))
            # 类里的方法也单独成 unit
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m = _unit_from_node(source, sub, "method", depth=1)
                    m.name = f"{node.name}.{sub.name}"
                    for c in m.chunks:
                        c.owner = m.name
                    units.append(m)

    units.sort(key=lambda u: u.start_line)
    return units


def _split_module_chunks(source: str, tree: ast.Module,
                         module_end: int) -> list[CodeChunk]:
    """模块级代码超长时按语句切。"""
    lines = source.splitlines()
    top_defs = [n for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef))]
    stop = (top_defs[0].lineno - 1) if top_defs else len(lines)

    chunks: list[CodeChunk] = []
    group: list[ast.AST] = []
    tokens = 0

    def flush() -> None:
        nonlocal group, tokens
        if not group:
            return
        s = group[0].lineno
        e = group[-1].end_lineno or group[-1].lineno
        chunks.append(CodeChunk(
            text="\n".join(lines[s - 1:e]), start_line=s, end_line=e,
            kind="block", owner="<module>",
        ))
        group = []
        tokens = 0

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            break
        s = node.lineno
        e = node.end_lineno or node.lineno
        t = estimate_tokens("\n".join(lines[s - 1:e]))
        if tokens + t > MAX_CHUNK_TOKENS:
            flush()
        group.append(node)
        tokens += t
    flush()
    return chunks


def split_file(path: str) -> list[CodeUnit]:
    """读文件并切分。文件过大或读不了时返回 []。"""
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return []
        with open(path, encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError:
        return []
    return split_code(source, detect_language(path))
