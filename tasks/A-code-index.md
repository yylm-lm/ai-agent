# GLM 任务卡 · 批次 A：代码库索引

> **这是本轮收益最大的一批。** 预计消耗 **45%** 的 3 亿 token。
>
> 依据：Cursor 的实测数据——在 grep 之上叠加语义搜索，
> agent 准确率提升 **12.5%**（区间 6.5%–23.5%）。
> 本项目当前**完全缺这一层**（已核实：`cold_store` 只索引对话轮次，
> 没有 `tree_sitter` / `ast.parse` / `repo_map` 任何痕迹）。

---

## 前置检查（GLM 必须先跑）

```powershell
cd D:\game\study
.\venv\Scripts\python.exe evals\run_evals.py
```

**期望**：`全部通过：266/266 个套件`，退出码 0。基线不过就别开始。

> 注：数字随套件增加而变化，**以实际为准**；退出码 0 才是基线健康。

---

## A0 · 先看懂现有检索架构（不写代码）

### 要读的文件

| 文件 | 重点看 |
|---|---|
| `chunking.py` | `Child` / `Turn` 数据类、`split_sections`、`split_children`、`MAX_CHILD_TOKENS=512` |
| `cold_store.py` | `index_turns`（第 446 行）、`retrieve_turns`（第 618 行）、表结构（第 303-370 行） |
| `hybrid_retrieval.py` | `BM25`、`rrf_fuse`、`RRF_K=60` |

### 必须理解的设计（不要推翻它）

**父子块**：父块 = 一整轮问答（返回给模型），子块 = 语义块（用于检索）。
这两者是**解耦**的，因为单条消息做检索单元会「答案只有一半」
（实测 reranker 给 -7.20 分），整轮做检索单元又会被长文本稀释。

**代码索引要沿用同一套思路**：

| 层 | 对话索引 | 代码索引（新） |
|---|---|---|
| 父块 | 一整轮问答 | **一整个函数 / 类** |
| 子块 | 语义段 | 函数内的**逻辑段**（或整个函数，看大小） |
| 检索 | BM25 + 向量 + RRF | 同左 |
| 返回 | 整轮 + 高亮 | **整个函数 + 命中行号** |

### 验收

报告里用**你自己的话**解释父子块为什么这样分层，以及代码索引如何映射。
这段不理解就动手，后面一定翻车。

---

## A1 · AST 分块（`code_chunking.py`）

### 要做什么

新建 `code_chunking.py`，实现**按语法结构**切分代码，不是按行数。

### 核心要求

```python
@dataclass
class CodeChunk:
    """代码子块：一个逻辑单元。"""
    text: str
    start_line: int          # 1-based
    end_line: int
    kind: str                # "function" / "class" / "method" / "module"
    qualified_name: str      # 如 "ColdStore.retrieve_turns"
    parent_name: str = ""    # 所属类名（方法时有）

@dataclass
class CodeUnit:
    """代码父块：整个函数或类。"""
    name: str
    kind: str
    start_line: int
    end_line: int
    signature: str           # 如 "def retrieve_turns(self, thread_id: str, ...)"
    docstring: str = ""
    chunks: list[CodeChunk] = field(default_factory=list)
```

**必须提供的函数**

```python
def split_code(source: str, language: str = "python") -> list[CodeUnit]:
    """把源码切成代码单元。"""

def detect_language(path: str) -> str:
    """按扩展名判断语言；未知返回 ""。"""
```

### 实现方式（二选一，自己权衡）

**方案 1：tree-sitter**（更准，支持多语言）
```powershell
.\venv\Scripts\python.exe -m pip install tree-sitter tree-sitter-python
```
然后加进 `requirements.txt`。

**方案 2：`ast` 模块**（Python 标准库，零依赖，只支持 Python）
```python
import ast
tree = ast.parse(source)
```

**建议先做方案 2**：项目主体是 Python，够用且不引入编译依赖。
如果 A1 顺利、token 还有余量，再扩展多语言。

### 硬性要求

1. **必须先能定位到行号**：`start_line` / `end_line` 必须准确，
   因为检索结果要返回「文件:行号」给模型去读。
2. **不切断语法结构**：一个函数不能被切成两半。
   如果函数超长（> 512 token），切的是**函数体内部的逻辑段**
   （连续的语句组），且每段都带函数签名作为语境前缀 ——
   这跟 `chunking.py` 的 `CONTEXT_PREFIX`（`【上下文：{heading}】`）同思路。
3. **模块级代码**（import 之后、第一个函数之前）也要成一个单元。
4. **语法错误的文件不能崩**：返回 `[]` 并记一条警告，不要抛异常。

### 验收标准（GLM 必须自己跑）

创建 `evals/test_code_chunking.py` 或在现有评估集里加套件，包含：

- [ ] 一个含 3 个函数 + 1 个类的测试文件，切出 **4 个 CodeUnit**
- [ ] 每个 unit 的 `start_line` / `end_line` 用 `source.splitlines()` 验证
      **真实行号**（写字面量，不要用被测代码算）
- [ ] 超长函数（> 512 token）被切成 **≥ 2 个 chunk**，且每个 chunk
      都含函数签名
- [ ] 语法错误文件返回 `[]` 且不抛异常
- [ ] 空文件返回 `[]`
- [ ] 单行文件（如 `x = 1`）返回 1 个 module 级 unit

**必须验证「能失败」**：
把 `start_line` 的算法故意改错（例如 +1），确认你的测试**变红**，然后还原。
在报告里写明这一步做了。

---

## A2 · 代码向量索引（新表，与对话索引隔离）

### 要做什么

在 `cold_store.py` 里**新增**代码索引能力，**不要动现有的对话索引逻辑**。

### 新表（与现有 `turns`/`children` 完全隔离）

```sql
CREATE TABLE IF NOT EXISTS code_units (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_hash TEXT NOT NULL,   -- 区分不同项目
    path TEXT NOT NULL,             -- 相对工作区的路径
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    docstring TEXT NOT NULL DEFAULT '',
    file_mtime REAL NOT NULL DEFAULT 0,   -- 用于增量更新
    UNIQUE(workspace_hash, path, name, start_line)
);

CREATE TABLE IF NOT EXISTS code_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    FOREIGN KEY(unit_id) REFERENCES code_units(id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS vec_code_chunks USING vec0(
    embedding float[512]     -- 必须用 _embedding_dim() 的实际值，不要写死
);
```

> ⚠️ `512` 是当前 `BAAI/bge-small-zh-v1.5` 的维度。
> **必须从 `ColdStore._embedding_dim()` 取**，不要写字面量——
> 换 embedding 模型时写死会直接崩。

### 必须实现的 API

```python
def index_code(self, root: str, incremental: bool = True) -> int:
    """索引一个代码库，返回处理的文件数。

    incremental=True：只处理新增/修改的文件（比对 file_mtime）。
    """

def retrieve_code(self, query: str, top_k: int = 5) -> list[dict]:
    """检索代码，返回：
    [{"path", "name", "kind", "start_line", "end_line",
      "signature", "docstring", "text", "score"}, ...]
    """
```

### 硬性要求

1. **必须跳过**：`.git/`、`venv/`、`.models/`、`.agent_data/`、
   `__pycache__/`、`dist/`、`node_modules/`、`*.db`
   （直接复用 `tools_fs.py` 的 `_is_denied` 逻辑，不要另写一份）
2. **大文件保护**：单文件超过 **500KB** 跳过（记警告）
3. **单库上限**：最多索引 **2000 个文件**，超了截断并警告
4. **增量更新**：`file_mtime` 变了才重新切分/embedding
5. **embedding 走现有 `self._embed()`**，不要初始化第二个模型

### 验收标准

- [ ] 对 `D:\game\study` 本身跑 `index_code`，**不崩**，报告文件数
- [ ] `retrieve_code("怎么做向量检索")` 能命中 `cold_store.py` 里
      的 `retrieve_turns` 或相关函数（top3 内）
- [ ] 故意在 `.git/` 放一个 `.py` 文件，确认**不被索引**
- [ ] 增量：第二次跑 `index_code` 处理文件数 **显著少于**第一次
      （具体数字写进报告）
- [ ] 现有全部套件**仍然全过**（新表不能影响对话检索）

---

## A3 · 检索工具 `search_code`

### 要做什么

在 `agent_mvp.py` 的 `create_coding_tools()`（第 885 行）里加新工具。

### 提前说明一个约束

`create_coding_tools()` 的返回值是**工具列表**。加工具要同时改：

| 位置 | 改动 |
|---|---|
| `agent_mvp.py:1070` | 返回列表里加 `search_code` |
| `agent_mvp.py:147` `CONFIRM_TOOLS` | **不加**（这是读操作，不该拦） |
| `evals/run_evals.py` | `eval_coding_tools` 里工具数断言：11 → 12 |

### 工具签名

```python
@tool
def search_code(query: str, top_k: int = 5) -> str:
    """语义检索代码库：用自然语言描述你想找的代码。

    适用场景：
    - "哪里处理 token 过期"
    - "怎么做向量检索"
    - "哪个函数负责写文件"

    **不适用**：
    - 找**具体字符串** → 用 search_files（正则搜内容）
    - 找**文件名** → 用 glob_files

    返回格式：
    ```
    [冷存储检索] cold_store.py:618-720  retrieve_turns
      def retrieve_turns(self, thread_id: str, query: str, ...)
      <<< 命中片段 >>>
      ...
    ```
    """
```

### 关键要求

**工具描述必须讲清三者的分工**。模型选错工具是常见失败，
现有 `AGENTS.md` 里已经有一张工具速查表，**同步更新它**。

### 验收标准

- [ ] 工具注册成功，`create_coding_tools()` 返回 **12 个**
- [ ] `evals` 里工具数断言改成 12，且**总套件数仍是 155**（不增不减）
- [ ] `CONFIRM_TOOLS` **不含** `search_code`（读操作不该拦）
- [ ] 真实调用一次（可用假模型或直接 `search_code.invoke({...})`），
      返回内容包含 `文件:行号`
- [ ] `AGENTS.md` 的工具速查表加了 `search_code` 一行

---

## A4 · 评估：检索质量

### 要做什么

新建 `evals/cases_code.py`，放 **≥ 20 条**「自然语言问代码位置」样本。

### 样本格式

```python
# (查询, 期望命中的路径, 期望命中的函数/类名, 说明)
CODE_RETRIEVAL_CASES = [
    ("怎么把对话切成父子块", "chunking.py", "split_children", "实现细节"),
    ("向量检索在哪里", "cold_store.py", "retrieve_turns", "核心函数"),
    # ... 至少 20 条
]
```

### 样本要求

**必须覆盖多种问法**：

| 类型 | 例子 | 最少条数 |
|---|---|---|
| 功能描述 | "怎么写文件" → `write_file` | 6 |
| 概念查询 | "什么处理重排" → `MIN_RERANK_SCORE` | 4 |
| 位置查询 | "工具在哪里注册" → `create_coding_tools` | 4 |
| 间接描述 | "改错怎么回退" → `git_restore` | 3 |
| 只知现象不知名称 | "为什么对话会丢" → 迁移/热窗口相关 | 3 |

### 评估套件

在 `evals/run_evals.py` 里加 `eval_code_retrieval(r)`：

- 打印 `[17/18] 代码检索`
- 计算 **top1 命中率** 和 **top3 命中率**
- 阈值：**top1 ≥ 80%**、**top3 ≥ 95%**
- 打印每条失败的样本（查询 / 期望 / 实际）

### 必须做的验证

- [ ] **20 条样本全部实际跑过**，把真实 top1/top3 写进报告
- [ ] **故意把 `retrieve_code` 的排序改坏**（例如 reverse），
      确认评估**变红**，然后还原
- [ ] 如果 top1 达不到 80%，**不要降低阈值**——先分析是样本问题
      还是实现问题，把分析写进报告

> 阈值不许为了让测试通过而调低。这是假保护。

---

## A5 · 接入桌面 app 与文档

### 要做什么

1. **`server.py`**：启动时可选地索引当前工作区
   （`/api/settings` 里加开关 `index_code: true/false`，默认 **false** ——
   索引大项目要时间，不该强制）
2. **`ARCHITECTURE.md`**：新增一节讲代码索引
   （建议放在第 19 节之前，编号顺延 —— 注意全文所有 `[N/M]` 和章节号要同步）
3. **`README.md`**：工具表加 `search_code`
4. **`AGENTS.md`**：工具速查表加 `search_code`

### 验收标准

- [ ] 文档章节编号**连续且唯一**（用 `re.findall(r"^## (\d+)\.", doc, re.M)` 验证）
- [ ] `evals/run_evals.py` 里 `[N/M]` 的 M 全部一致（现在是 17，加了代码检索就是 18）
- [ ] 桌面 app 的离线测试仍然全过（`eval_desktop_app`）

---

## 完成标准

全部满足才算这批做完：

1. `evals/run_evals.py` 返回 0，套件数 **155 + 新增的代码检索套件**
2. 报告包含：`index_code` 处理文件数、`retrieve_code` 的 top1/top3 实测值、
   增量效果、至少 3 次「破坏→变红→还原」的记录
3. 文档同步（ARCHITECTURE / README / AGENTS）
4. 至少 5 个提交，message 英文

---

## 不要在批次 A 里做的事

- ❌ 不要改 `chunking.py` 里对话分块的逻辑（那是稳定的，有套件守着）
- ❌ 不要改 `MIN_RERANK_SCORE` / `MIN_VECTOR_CONFIDENCE` 等已标定阈值
- ❌ 不要默认开启 `enable_rerank`（会多下 1077MB）
- ❌ 不要把代码索引和对话索引混在同一张表
- ❌ 不要碰 `.env` / `.git/` / `.models/` / `venv/` / `*.db`
- ❌ 不要 push

---

## 如果卡住了

**优先报告，不要硬猜**。报告里写：

1. 卡在哪一步
2. 你观察到什么（报错原文、实际 vs 期望）
3. 你试过什么

不要为了「看起来做完了」而降低验收标准或跳过验证。
