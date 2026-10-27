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
| — | — | — | 待开始 |

> 状态填：`done` / `skipped`（附原因）/ `blocked`（附原因）

---

## 一批做完后

停下。**不要自动开始下一批。**

在报告里写清：
1. 完成了几步，跳过几步，为什么跳过
2. `git log --oneline` 的实际输出
3. `evals` 的套件数变化（从 172 变成多少）
4. 有没有「破坏→变红→还原」的验证记录

然后等人工确认再继续下一批。
