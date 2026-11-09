# GLM 任务卡 · 批次 B：CI 与回归防护

> 目标：让每一次改动都能被**自动判定**。这是后续三批的前提——
> 没有 CI，GLM 改错的成本全落在人身上。
>
> 预计消耗：约 **8%** 的 3 亿 token（其余批次共 82%，留 10% 重试）。

---

## 前置检查（GLM 必须先跑，确认基线）

```powershell
cd D:\game\study
.\venv\Scripts\python.exe evals\run_evals.py
```

**期望**：最后一行是 `全部通过：266/266 个套件`，退出码 0。

> 注：此数字随套件增加而变化。**以实际跑出来的为准**，
> 只要退出码是 0 就说明基线健康；数字对不上不是错误。

如果基线不过，**停下来报告**，不要开始改代码。

---

## B1 · GitHub Actions 工作流

### 背景

项目现在**没有任何 CI**（已核实：无 `.github/` 目录）。
所有验证靠人手动跑 `evals/run_evals.py`。

### 要做什么

创建 `.github/workflows/eval.yml`：

**触发条件**
- `push` 到任意分支
- `pull_request`

**任务矩阵**
```yaml
runs-on: windows-latest      # 必须 Windows：项目依赖 Git Bash 路径
```

**步骤**
1. `actions/checkout@v4`
2. `actions/setup-python@v5`，`python-version: '3.13'`（venv 实测版本）
3. **安装 Git Bash** —— `windows-latest` 已自带，但要显式验证：
   ```yaml
   - name: Verify bash
     shell: bash
     run: bash --version
   ```
4. 装依赖：`python -m pip install -r requirements.txt`
5. 跑评估：`python evals/run_evals.py`

**关键约束（每一条都有原因，不要改）**

| 约束 | 原因 |
|---|---|
| `shell: bash` | `tools_shell.py` 硬性要求 bash，缺了会抛错 |
| 不要设 `AGENT_WORKSPACE` | 默认走模块目录，CI 里就是 checkout 出来的仓库 |
| 不要设 `AGENT_ENABLE_RERANK` | 默认 False（省 1077MB 下载），CI 也不该下重排模型 |
| 超时 `timeout-minutes: 30` | 首次要下 91MB embedding 模型，慢 |

### 关于模型缓存

embedding 模型 91MB 每次 CI 重下很浪费。用缓存：

```yaml
- uses: actions/cache@v4
  with:
    path: .models
    key: fastembed-bge-small-zh-v1.5-v1
```

**注意**：`.models/` 在 `.gitignore` 里，缓存走 `actions/cache` 不受影响。

### 验收标准

GLM 必须自己验证：

- [ ] `.github/workflows/eval.yml` 文件存在且 YAML 语法合法
      （用 `python -c "import yaml; yaml.safe_load(open('.github/workflows/eval.yml'))"`
      检查，如果没有 pyyaml 就用 `pip install pyyaml` 临时装）
- [ ] 本地跑 `python evals/run_evals.py` 仍返回 0
- [ ] workflow 里 `shell: bash` 出现在需要 bash 的步骤上

**无法本地验证的部分**（CI 只有 push 后才跑）：
请在报告里写明「workflow 已创建，待首次 push 验证」，
不要声称「CI 已通过」——那是没发生的事。

---

## B2 · 让 CI 真的能抓住退化

### 背景

光有 workflow 不够，要证明它**在该红的时候会红**。

### 要做什么

1. 先提交 B1 的 workflow（见「提交规范」）
2. 在本地**故意制造一个退化**，例如把 `context_manager.py` 里
   `HOT_WINDOW_TOKENS = SUMMARIZE_AT_TOKENS` 改成 `32_768`
3. 跑评估，确认**变红**（这是本地验证，CI 红不红要 push 后才知道）
4. **立刻还原**
5. 把「哪个改动会让评估变红」记进报告

> ⚠️ **破坏性验证必须在临时副本上做，不要改真实工作区。**
> 这条是血泪教训：本项目历史上曾在真实工作区做破坏性验证，
> 结果把 `.env`（含 API key）写成了 1 个字节，导致所有真实 API 测试失效。
>
> 正确做法：
> ```powershell
> $tmp = "$env:TEMP\degrade_test"
> Copy-Item D:\game\study -Destination $tmp -Recurse
> # 在 $tmp 里改，在 $tmp 里跑
> ```

### 验收标准

- [ ] 报告里写明「改了什么 → 评估变红 → 已还原」
- [ ] 真实工作区的 `git status` 干净（`git checkout -- <file>` 还原后确认）

---

## B3 · 评估耗时监控

### 背景

实测全量评估 **44.5 秒**（本机，模型已缓存）。
CI 上会更慢（冷缓存要下 91MB）。

如果哪天有人改得评估变成 3 分钟，说明引入了慢路径，要有人知道。

### 要做什么

在 `evals/run_evals.py` 的 `main()` 里加耗时统计：

```python
import time
start = time.perf_counter()
# ... 跑所有套件 ...
elapsed = time.perf_counter() - start
```

然后在总结处打印，并加一条**软告警**（不失败，只提示）：

| 耗时 | 行为 |
|---|---|
| < 90 秒 | 正常 |
| ≥ 90 秒 | 打印警告，**不失败** |

**为什么是软告警**：CI 机器性能不可控，硬失败会误伤。

### 验收标准

- [ ] 评估结束时打印总耗时
- [ ] 耗时 ≥ 90 秒时打印警告（可以用环境变量模拟测试，
      例如临时把阈值设为 0.1 秒，确认警告出现，再改回 90）
- [ ] 评估总数仍是 155（不能因为加代码改变了套件数）

---

## 提交规范

每完成一个子任务就提交一次（不要攒）：

```powershell
git add -A
git commit -m "<英文描述，一句话说清做了什么>"
```

**不要 push**。push 由人来做。

提交前必须：
- [ ] `git status` 里没有 `.env` / `*.db` / `_*.txt` 之类临时文件
- [ ] 没有 `sk-` 开头的真实 key（`git diff --cached | Select-String "sk-[A-Za-z0-9]{20,}"` 应为空）

---

## 不要在批次 B 里做的事

- ❌ 不要改 `cold_store.py` / `hybrid_retrieval.py` 的检索逻辑（那是批次 A）
- ❌ 不要改 `requirements.txt` 的版本号
- ❌ 不要碰 `.env` / `.git/` / `.models/` / `venv/` / `*.db`
- ❌ 不要在项目根目录留临时脚本（用 `%TEMP%`）
- ❌ 不要 push

---

## 完成标准

全部满足才算这批做完：

1. `evals/run_evals.py` 返回 0，总数 **155**（不变）
2. `.github/workflows/eval.yml` 存在且语法合法
3. 报告写清：改了什么、怎么验证的、什么还没验证（CI 未 push 过）
4. 至少 2 个提交，message 是英文
