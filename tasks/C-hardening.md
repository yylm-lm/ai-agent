# GLM 任务卡 · 批次 C：健壮性压测

> 预计消耗 **25%** 的 3 亿 token。
> 这批的特点是**每个子任务独立**，适合并行或分多次做。

---

## 前置检查

eeepowershell
cd D:\game\study
.\venv\Scripts\python.exe evals\run_evals.py
eee
期望 e全部通过：155/155e（如果已经做了批次 A，数字会更大——以实际为准）。

---

## C1 · eColdStoree 并发压测

### 背景

ecold_store.py:281-282e 有：
eeepython
self.conn = sqlite3.connect(db_path, check_same_thread=False)
self._lock = threading.RLock()
eee

echeck_same_thread=Falsee 说明**允许多线程共用一条连接**，
而 SQLite 的写操作本身不是线程安全的——靠 eRLocke 挡。
但**从来没验证过锁是否真的够**。

### 要做什么

新建 eevals/eval_concurrency.pye，实现：

eeepython
def stress_cold_store(threads: int = 8, turns_per_thread: int = 20) -> dict:
    """多线程并发索引 + 检索，返回统计。"""
eee

**压测内容**

| 操作 | 并发度 | 检查点 |
|---|---|---|
| eindex_turnse 不同 thread_id | 8 线程 × 20 轮 | 无 edatabase is lockede、无数据丢失 |
| eretrieve_turnse 同时查 | 8 线程 × 50 次 | 结果稳定、不崩 |
| 边索引边检索 | 4 写 + 4 读 | 不脏读、不崩 |

### 判定标准

- [ ] 所有线程正常结束，**无异常**
- [ ] 索引完成后 eSELECT COUNT(*) FROM turnse 等于预期值
      （8 线程 × 20 轮 = 160，**写字面量**）
- [ ] 总耗时 < 60 秒（超了说明锁粒度过粗，记进报告）
- [ ] **故意去掉 e_locke**（改成 econtextlib.nullcontext()e），
      确认压测**变红**，然后还原

> 最后一条最重要：不做这一步，你不知道锁到底有没有用。

---

## C2 · eRollingStateStoree 并发

### 背景

erolling_state.py:208-209e 同样的结构。而且它有个**更微妙的问题**：
cursor 推进依赖「所有待确认工具都有结果了」，并发场景下容易重复推进。

### 要做什么

压测：

- [ ] 8 线程同时 eupdate_from_messagese 同一个 thread_id
- [ ] 检查 cursor 最终值**只推进一次**（不是 8 次）
- [ ] 检查 eeditse / ecommandse 没有重复条目

### 验收

- [ ] 压测套件加进 eevalse，且**故意破坏 cursor 守卫**能让它变红
      （把 eif not (pending_ids - answered_ids)e 改成 eif Truee）

---

## C3 · 大文件与边界

### 背景

现有保护（已核实）：

| 常量 | 值 | 位置 |
|---|---|---|
| eMAX_READ_CHARSe | 200,000 | etools_fs.py:132e |
| eMAX_WRITE_CHARSe | 500,000 | etools_fs.py:134e |
| 搜索跳过阈值 | 1,000,000 字节 | etools_fs.py:444e |

这些**从来没在真实大文件上测过**。

### 要做什么

新建 eevals/eval_limits.pye：

| 用例 | 期望 |
|---|---|
| 读 1MB 文件 | 拒绝，提示「用 offset/limit」 |
| 读 199KB 文件 | 成功 |
| 写 600KB 内容 | 拒绝，提示超限 |
| 写 499KB | 成功 |
| esearch_filese 扫含 2MB 文件的目录 | 跳过该文件，不崩 |
| eread_filee 二进制文件（如 e.pdbe） | 明确报错，不返回乱码 |
| 空文件 / 只有换行的文件 | 正常处理 |

### 验收

- [ ] 全部用例有断言，且**写的是字面量**
      （例如「读 1MB 应该报错」——不要去 import eMAX_READ_CHARSe 再算，
      直接写 eassert "超过" in resulte）
- [ ] 临时文件用 etempfilee，跑完清理

---

## C4 · 长对话（200 轮）

### 背景

压缩阈值（已核实）：
eeepython
CONTEXT_WINDOW_TOKENS = 1_048_576
SUMMARIZE_AT_RATIO = 0.8
SUMMARIZE_AT_TOKENS = 838,860
eee

**819K token 才触发压缩** —— 按实测密度（20 轮 ≈ 16,880 tokens），
要 **近 1000 轮**才触发。所以「200 轮」其实**测不到压缩**。

### 要做什么

**先算清楚再设计用例**：

1. 造 200 轮对话（每轮含工具输出，模拟真实编码场景）
2. 统计实际 token 数
3. **显式用小阈值测压缩**：eContextManager(summarize_at_tokens=50_000)e
4. 验证：
   - 压缩后早期事实**仍可检索**
   - 压缩次数合理（不是每轮都压）
   - 压缩后热窗口仍含最新若干轮

### 验收

- [ ] 报告给出 200 轮的**实测 token 数**
- [ ] 用 50K 阈值时压缩**确实触发**（记录触发次数）
- [ ] 压缩后能从冷存储检索回第 1 轮的事实
- [ ] 现有 eeval_compressed_recalle 套件仍全过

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

- [ ] 用 `evals/support/fake_llm_server.py`（已存在）注入这些错误
- [ ] 断言错误信息里**不含 esk-e 开头的 key**
      （eassert "sk-" not in str(err)e）
- [ ] 每种场景都有独立断言

---

## 完成标准

1. eevalse 返回 0，套件数增加（记录增量）
2. 每个 C 子任务都有「破坏→变红→还原」验证
3. 报告包含所有**实测数字**（耗时、token 数、通过率）
4. 临时文件全部清理（egit statuse 干净）

---

## 不要在批次 C 里做的事

- ❌ 不要为了「压测通过」而放宽锁或去掉检查
- ❌ 不要在项目根目录放大文件做测试（用 e%TEMP%e）
- ❌ 不要改 eMAX_READ_CHARSe 等常量（只测现有值）
- ❌ 不要碰 e.enve / e.git/e / e.models/e / evenv/e / e*.dbe
- ❌ 不要 push
