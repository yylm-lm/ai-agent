# GLM 任务卡 · 批次 C：健壮性压测

> 预计消耗 **25%** 的 3 亿 token。
> 这批的特点是**每个子任务独立**，适合并行或分多次做。

---

## 前置检查

```powershell
cd D:\game\study
.\venv\Scripts\python.exe evals\run_evals.py
```
期望 `全部通过：155/155`（如果已经做了批次 A，数字会更大——以实际为准）。

---

## C1 · `ColdStore` 并发压测

### 背景

`cold_store.py:281-282` 有：
```python
self.conn = sqlite3.connect(db_path, check_same_thread=False)
self._lock = threading.RLock()
```

`check_same_thread=False` 说明**允许多线程共用一条连接**，
而 SQLite 的写操作本身不是线程安全的——靠 `RLock` 挡。
但**从来没验证过锁是否真的够**。

### 要做什么

新建 `evals/eval_concurrency.py`，实现：

```python
def stress_cold_store(threads: int = 8, turns_per_thread: int = 20) -> dict:
    """多线程并发索引 + 检索，返回统计。"""
```

**压测内容**

| 操作 | 并发度 | 检查点 |
|---|---|---|
| `index_turns` 不同 thread_id | 8 线程 × 20 轮 | 无 `database is locked`、无数据丢失 |
| `retrieve_turns` 同时查 | 8 线程 × 50 次 | 结果稳定、不崩 |
| 边索引边检索 | 4 写 + 4 读 | 不脏读、不崩 |

### 判定标准

- [ ] 所有线程正常结束，**无异常**
- [ ] 索引完成后 `SELECT COUNT(*) FROM turns` 等于预期值
      （8 线程 × 20 轮 = 160，**写字面量**）
- [ ] 总耗时 < 60 秒（超了说明锁粒度过粗，记进报告）
- [ ] **故意去掉 `_lock`**（改成 `contextlib.nullcontext()`），
      确认压测**变红**，然后还原

> 最后一条最重要：不做这一步，你不知道锁到底有没有用。

---

## C2 · `RollingStateStore` 并发

### 背景

`rolling_state.py:208-209` 同样的结构。而且它有个**更微妙的问题**：
cursor 推进依赖「所有待确认工具都有结果了」，并发场景下容易重复推进。

### 要做什么

压测：

- [ ] 8 线程同时 `update_from_messages` 同一个 thread_id
- [ ] 检查 cursor 最终值**只推进一次**（不是 8 次）
- [ ] 检查 `edits` / `commands` 没有重复条目

### 验收

- [ ] 压测套件加进 `evals`，且**故意破坏 cursor 守卫**能让它变红
      （把 `if not (pending_ids - answered_ids)` 改成 `if True`）

---

## C3 · 大文件与边界

### 背景

现有保护（已核实）：

| 常量 | 值 | 位置 |
|---|---|---|
| `MAX_READ_CHARS` | 200,000 | `tools_fs.py:132` |
| `MAX_WRITE_CHARS` | 500,000 | `tools_fs.py:134` |
| 搜索跳过阈值 | 1,000,000 字节 | `tools_fs.py:444` |

这些**从来没在真实大文件上测过**。

### 要做什么

新建 `evals/eval_limits.py`：

| 用例 | 期望 |
|---|---|
| 读 1MB 文件 | 拒绝，提示「用 offset/limit」 |
| 读 199KB 文件 | 成功 |
| 写 600KB 内容 | 拒绝，提示超限 |
| 写 499KB | 成功 |
| `search_files` 扫含 2MB 文件的目录 | 跳过该文件，不崩 |
| `read_file` 二进制文件（如 `.pdb`） | 明确报错，不返回乱码 |
| 空文件 / 只有换行的文件 | 正常处理 |

### 验收

- [ ] 全部用例有断言，且**写的是字面量**
      （例如「读 1MB 应该报错」——不要去 import `MAX_READ_CHARS` 再算，
      直接写 `assert "超过" in result`）
- [ ] 临时文件用 `tempfile`，跑完清理

---

## C4 · 长对话（200 轮）

### 背景

压缩阈值（已核实）：
```python
CONTEXT_WINDOW_TOKENS = 1_048_576
SUMMARIZE_AT_RATIO = 0.8
SUMMARIZE_AT_TOKENS = 838,860
```

**819K token 才触发压缩** —— 按实测密度（20 轮 ≈ 16,880 tokens），
要 **近 1000 轮**才触发。所以「200 轮」其实**测不到压缩**。

### 要做什么

**先算清楚再设计用例**：

1. 造 200 轮对话（每轮含工具输出，模拟真实编码场景）
2. 统计实际 token 数
3. **显式用小阈值测压缩**：`ContextManager(summarize_at_tokens=50_000)`
4. 验证：
   - 压缩后早期事实**仍可检索**
   - 压缩次数合理（不是每轮都压）
   - 压缩后热窗口仍含最新若干轮

### 验收

- [ ] 报告给出 200 轮的**实测 token 数**
- [ ] 用 50K 阈值时压缩**确实触发**（记录触发次数）
- [ ] 压缩后能从冷存储检索回第 1 轮的事实
- [ ] 现有 `eval_compressed_recall` 套件仍全过

---

## C5 · 错误路径

### 要做什么

| 场景 | 期望行为 |
|---|---|
| base_url 指向不存在的地址 | 可读错误，不死循环重试 |
| API key 错误（401） | 提示「鉴权失败」，**不回显 key** |
| 请求超时 | 提示超时，**可重试** |
| 断网（DNS 失败） | 可读错误 |
| 模型返回非法 JSON | 不崩，有降级 |

### 验收

- [ ] 用 `evals/fake_llm_server.py`（已存在）注入这些错误
- [ ] 断言错误信息里**不含 `sk-` 开头的 key**
      （`assert "sk-" not in str(err)`）
- [ ] 每种场景都有独立断言

---

## 完成标准

1. `evals` 返回 0，套件数增加（记录增量）
2. 每个 C 子任务都有「破坏→变红→还原」验证
3. 报告包含所有**实测数字**（耗时、token 数、通过率）
4. 临时文件全部清理（`git status` 干净）

---

## 不要在批次 C 里做的事

- ❌ 不要为了「压测通过」而放宽锁或去掉检查
- ❌ 不要在项目根目录放大文件做测试（用 `%TEMP%`）
- ❌ 不要改 `MAX_READ_CHARS` 等常量（只测现有值）
- ❌ 不要碰 `.env` / `.git/` / `.models/` / `venv/` / `*.db`
- ❌ 不要 push
