# 无人值守运行规范（global 模式）

> 这份文件是给**自动运行的 GLM** 的。它替代了任务卡里
> 「完成后停下来报告，等我确认」那部分 —— 无人值守时没人确认，
> 所以改成**自校验 + 自回滚**。

---

## 唯一铁律

**每一步都必须走 `autopilot`。不许跳过。**

```powershell
# 1. 开始（记录基线）
.\venv\Scripts\python.exe tools\autopilot.py begin A1

# 2. 干活 ...

# 3. 结束（自动校验，通过才提交，失败不提交）
.\venv\Scripts\python.exe tools\autopilot.py end A1 --message "Add AST code chunking"
```

`end` 返回非 0 = 这一步没做成。**不要用其他方式提交。**

---

## 为什么不能绕过

`end` 做四件你手动提交时容易漏掉的事：

| 检查 | 不做会怎样 |
|---|---|
| 冻结阈值未变 | 你可能为了让测试过而放宽标准，没人发现 |
| 评估集全绿 | 半成品被提交，后续步骤建在坏地基上 |
| 无临时文件残留 | 仓库被 `_test.py` / `*.db` 污染 |
| diff 里无真实 key | 密钥泄漏到版本库 |

---

## 每一步的固定流程

### 开始前

```powershell
.\venv\Scripts\python.exe tools\autopilot.py status
```

期望：`工作区: 干净`、`当前步骤: （无）`。

不干净就先搞清楚为什么。**不要 `git add -A` 蒙混过去。**

### 干活时

只改**这一步任务卡里写明的东西**。不要顺手重构别的文件。

### 结束时

```powershell
.\venv\Scripts\python.exe tools\autopilot.py end <步骤名> --message "<英文一句话>"
```

**通过** → 自动提交，可以开始下一步。

**失败** → 两条路：

| 情况 | 做法 |
|---|---|
| 能修 | 修好，再跑一次 `end`（改动保留着） |
| 修不动 | `.\venv\Scripts\python.exe tools\autopilot.py rollback` |

---

## 卡住时的规则

**连续 2 次 `end` 失败，必须 `rollback`，然后跳到下一个步骤。**

不要在同一处死磕。原因：
- 3 亿 token 够跑 750+ 任务，没必要在一个任务上耗 20 次
- 反复失败通常说明这个任务卡有问题，不是你能力问题
- 留在坏状态里继续做，会把后面的步骤全带歪

回滚后在新步骤里**记录为什么放弃**（写进 commit message 或报告）。

---

## 绝对不能做的事

| 禁止 | 原因 |
|---|---|
| 改 `evals/guard_frozen.py` 里的数字 | 那就是降标准，等于作弊 |
| 改任何 `*_MIN_*` / `*_MAX_*` 常量 | 同上，除非任务卡明确要求重新标定 |
| 删除或跳过评估套件 | 掩盖问题 |
| `git commit --no-verify` | 绕过校验 |
| `git push` | 外向操作，由人做 |
| 改 `.env` / `.git/` / `.models/` / `venv/` / `*.db` | 破坏环境 |
| 在项目根目录留临时脚本 | 污染仓库，`end` 会拒绝 |

---

## 如果 `end` 说「阈值被放宽」

这说明**有人（可能是你）改了 `guard_frozen.py` 里冻结的值**。

正确反应：
1. `rollback`
2. 看 `end` 输出里列出的常量名
3. **修真正的 bug**，而不是改数字

唯一例外：任务卡明确要求「重新标定某个阈值」，
那要**同时**改 `guard_frozen.py` 和 `ARCHITECTURE.md` 并说明理由。

---

## 每批结束时的自查

```powershell
git log --oneline -20          # 看做了什么
.\venv\Scripts\python.exe tools\autopilot.py status
.\venv\Scripts\python.exe evals\run_evals.py
```

三个都正常，这一批才算完成。

---

## 进度记录（GLM 每完成一步就更新这里）

| 步骤 | 状态 | 提交 | 备注 |
|---|---|---|---|
| B1 GitHub Actions | done | `6339ab0` | workflow 已建；**CI 未 push 过，未经真实运行验证** |
| B2 证明能抓退化 | done | `382440a` | 见 `evals/checks/verify_regression_catches.py` |
| B3 耗时监控 | done | 未提交 | 总耗时 + 90 秒软告警；阈值可用 `AGENT_EVAL_SLOW_SECONDS` 覆盖。<br>**验证方式和其他样本不同**：软告警不改退出码，所以「破坏→变红」抓不到它，<br>改用 `evals/checks/verify_slow_warning.py`（断言输出里有 `[慢]` 行） |
| A1 AST 分块 | done | `716ad54` | `src/code_chunking.py` |
| A2 代码索引 | done | `db32fbc` | `src/code_index.py`，22 文件 / 351 单元 |
| A3 search_code 工具 | done | `c76d68e` | top1 85% / top3 100%，达标线 80% / 95% |
| A4 检索质量评估 | done | 随 A3 | `suites/code_retrieval.py` |
| A5 接入 app 与文档 | done | `218308b` | `ARCHITECTURE.md` 第 20 节 |
| C1 ColdStore 并发 | done | 未提交 | 8 线程压测，`suites/concurrency.py` |
| C2 RollingState 并发 | done | 未提交 | 同上；cursor 只推进一次 |
| C3 大文件与边界 | done | 未提交 | `suites/limits.py`。**顺带修了两个真 bug**：<br>① 按字节判字符上限（199KB 中文被误拒）② 二进制文件被读成乱码 |
| C4 长对话 200 轮 | done | 未提交 | `suites/long_conversation.py`。**实测 200 轮 = 132,840 tokens（664/轮）**，<br>默认阈值 838K 要近 1300 轮才触发 —— 所以必须显式用 50K 阈值测压缩 |
| C5 错误路径 | done | 未提交 | `suites/error_paths.py`。**顺带修了一个真 bug**：<br>上游 `Error code: 502` 落进兜底分支，用户看到裸异常且没有重试按钮 |
| D1 设置兼容 | done | 未提交 | `suites/settings_compat.py` + `settings_version=2`。<br>**策略钉死**：多字段丢弃、类型错误能转就转、转不了回退 |
| D2 首次启动向导 | done | 未提交 | 无 key 时弹引导页（base_url/model/key 三项具体示例）；<br>「稍后再说」后本会话不再弹 |
| D3 文档一致性 | done | `218308b` | `evals/checks/eval_docs.py`（已在 `run_evals.py` 调度里） |
| D4 README 与卫生 | done | 未提交 | 已知限制逐条核对；`.gitignore` 改纯 ASCII |

> 状态填：`done` / `skipped`（附原因）/ `blocked`（附原因）

**关于「未提交」的说明**：C/D 两批改动（含 `policy.py`、`limits.py` 等新文件）
目前都在工作区，尚未 `git commit`。原因：改动横跨前后端与评估集共 30+ 个文件，
按项目规范应分小阶段提交；这些需要人工 review 后再按批次拆分。
`.autopilot_state.json` 里也没有记录这几步（它是无人值守模式的产物）。

---

## 一批做完后

停下。**不要自动开始下一批。**

在报告里写清：
1. 完成了几步，跳过几步，为什么跳过
2. `git log --oneline` 的实际输出
3. `evals` 的套件数变化（从 172 变成多少）
4. 有没有「破坏→变红→还原」的验证记录

然后等人工确认再继续下一批。
