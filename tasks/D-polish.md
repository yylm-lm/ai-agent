# GLM 任务卡 · 批次 D：产品化收尾

> 预计消耗 **10%** 的 3 亿 token。这批任务小、独立、失败代价低。

---

## 前置检查

```powershell
cd D:\game\study
.\venv\Scripts\python.exe evals\run_evals.py
```
期望基线全绿。

---

## D1 · 设置兼容与升级路径

### 背景（已核实的现状）

`app_settings.py:37-55` 的 `DEFAULTS`：

```python
"base_url": "https://api.deepseek.com",
"api_key": "",
"model": "deepseek-flash",
"workspace": "",
"context_window": 1_048_576,
"enable_cold_store": False,
"enable_rerank": False,
"max_tool_rounds": 25,
```

`_normalize()`（第 134 行）负责把旧配置补上新字段。

### 要做什么

**问题**：如果将来 DEFAULTS 里**删掉**某个字段，旧 `settings.json` 里
还留着它——`_normalize` 是「只补缺、不过滤多余」还是「会丢掉」？**没测过**。

**要做的**：

1. 写测试覆盖三种情况：
   - 旧配置**缺字段** → 补默认值
   - 旧配置**多字段**（DEFAULTS 里没有的） → 不崩，行为明确（丢弃或保留，选一个并写进注释）
   - 旧配置**类型错误**（如 `max_tool_rounds: "25"` 字符串） → 转成 int 或报错，**不能静默用错类型**

2. 加显式的 `settings_version` 字段：
   ```python
   "settings_version": 2,
   ```
   为将来的迁移留锚点。

### 验收

- [ ] 三种情况都有断言，**字面量期望值**
- [ ] 类型错误的处理方式写进 `ARCHITECTURE.md`
- [ ] 现有桌面 app 测试全过

---

## D2 · 首次启动向导

### 背景

现在用户首次打开 app，设置页是空的 `api_key`。
他不知道该填什么、去哪里拿。

### 要做什么

在 `web/index.html` 里加**首次启动**判断：

| 条件 | 行为 |
|---|---|
| `api_key` 为空 | 自动跳到设置页，显示引导文案 |
| `workspace` 为空 | 提示「用当前目录」或让他选 |

**引导文案要具体**（不要写「请配置 API」）：

```
填一个 OpenAI 兼容接口：
  base_url   https://api.deepseek.com   （DeepSeek）
             https://api.openai.com/v1  （OpenAI）
  model      deepseek-flash / gpt-4o-mini
  api_key    在供应商控制台创建
填完点「测试连接」确认能用。
```

### 验收

- [ ] 用 `eval_desktop_app.py` 的 `fake_llm_server` 验证：
      空 key 时前端显示引导；填了 key 后引导消失
- [ ] 不破坏现有「连接测试」功能

---

## D3 · 文档一致性（机械但重要）

### 背景

项目现在文档量大：`ARCHITECTURE.md`（2100+ 行）、`README.md`、`AGENTS.md`、`agent.md`、`evals/README.md`。
批次 A 会新加一节，章节号要顺延——**很容易漏改**。

### 要做什么

写一个**可重复执行**的检查脚本 `evals/eval_docs.py`：

- [ ] `ARCHITECTURE.md` 章节号 `## N.` 连续且唯一（`[1,2,...,N]`）
- [ ] `evals/run_evals.py` 里 `[N/M]` 的 **M 全部一致**
- [ ] `ARCHITECTURE.md` 里引用的 `见 N.N 节` 都指向**存在的章节**
- [ ] `README.md` 里提到的文件**都真实存在**
- [ ] `AGENTS.md` 工具表里的工具名**都在 `create_coding_tools()` 里**
- [ ] 三份文档之间没有互相矛盾的数字（例如工具数）

### 关键要求

**这个脚本本身要进 `evals`**，作为常驻断言。
否则下次改文档又漂移。

### 验收

- [ ] 脚本存在且全过
- [ ] **故意删掉 ARCHITECTURE 的一节**，确认变红
- [ ] 加进 `run_evals.py` 的调度列表

---

## D4 · README 与仓库卫生

### 要做什么

1. **README 补「已知限制」**（如果批次 A 加了代码索引，加一条：
   索引是本地 embedding，跨语言支持有限）
2. **新增 `tasks/` 目录说明**：这是给 GLM 的任务卡，
   要不要进版本库？建议**进**（可追溯），在 README 里说明用途
3. **检查 `.gitignore`**：
   - `.agent_data/`（运行时数据）
   - `.models/`（1.1GB 模型）
   - `tasks/` 是否该忽略？→ **不忽略**，它是文档
4. **清理历史遗留**：
   ```powershell
   git status --short
   ```
   有没有遗留的 `_*.txt` / `_*.py` 测试文件？有就清掉。

### 验收

- [ ] `git status` 干净（除了预期的未跟踪任务卡）
- [ ] README 的「已知限制」表**每行都真实成立**（不要写过时的话）
- [ ] 提交

---

## 完成标准

1. `evals` 返回 0，新增 `eval_docs` 套件
2. `git status` 干净
3. 报告写清每项做了什么、验证了什么
4. 至少 3 个提交

---

## 不要在批次 D 里做的事

- ❌ 不要为了「文档一致」而改代码行为（应该改文档）
- ❌ 不要删除 `ARCHITECTURE.md` 里的历史记录（那些实测数据有价值）
- ❌ 不要碰 `.env` / `.git/` / `.models/` / `venv/` / `*.db`
- ❌ 不要 push
