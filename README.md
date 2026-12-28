# AI Agent MVP — 工具调用型编码助手

> 一个从零手写的 LangChain coding agent：用自然语言驱动代码读写、命令执行和
> Git 操作。核心在**上下文管理**、**混合检索**与**离线评估体系**三块，不是又一个聊天框。

![Python](https://img.shields.io/badge/Python-3.13-blue)
![LangChain](https://img.shields.io/badge/LangChain-1.4-green)
![eval suites](https://img.shields.io/badge/evals-24%20suites-brightgreen)

---

## 它解决什么问题

主流 coding agent（Claude Code / Cursor）把「该给模型看什么」藏在实现里。
这个项目把那部分拆开做，重点是四个工程问题：

| 问题 | 这里的做法 |
|---|---|
| **上下文会满** | 按 token 预算裁剪而非按轮次，并按消息类型加权 |
| **模型会乱调工具** | 13 个工具带安全边界：路径沙箱、命令黑名单、写前必读 |
| **历史和代码怎么找回来** | 对话历史走 BM25 + 向量 + RRF 混合检索；代码走符号骨架 + 语义索引 |
| **不确定的输出怎么验证** | 24 个套件的离线评估 + 冻结阈值 + 变异测试 |

---

## 四个值得看的设计

### 1. 上下文管理：按 token 算，不按轮次

一轮里可能塞了 655 tokens 的工具输出，也可能只有 8 tokens 的「好的」。
按轮次裁剪对两者一视同仁 —— 要么浪费预算，要么突然砍掉大量内容。

这里改成：从最新往回填，按 token 预算算。同时给消息类型加权
（用户问题 3.0 / 助手回答 1.5 / 工具输出 0.5），预算不足时先砍工具输出。

单条消息还有双重上限：相对比例 25% + 绝对上限（窗口的 5%，约 2800 行代码）。
超限截断并**告知模型它只看到了一部分**，让它改用 `offset`/`limit` 分段读。

### 2. 工具层：安全边界不在中间件里

门禁放在**工具层**而不是中间件 —— 因为 CLI、评估集、直接构造工具的入口
都会绕过中间件。

- `write_file` / `patch_file` 必须先 `read_file`，且记录文件指纹
- 路径沙箱挡住 `.env`、`.git/`、`.models/`、`*.db`
- **没有删除工具，也没有 `push`** —— 不可逆操作交给人

### 3. 检索：历史和代码是两套

对话历史召回走**混合检索**（`hybrid_retrieval.py` + `cold_store.py`）：
子块级手写 BM25 与 bge-small-zh 向量双路召回，用 RRF（k=60）按排名融合
—— 两路分数不在一个量纲，按排名融才不用硬凑权重；融合后按父块聚合，
返回整轮对话而不是半个答案。召回结果互相矛盾时做冲突检测，
置信度太低时明确拒答而不是硬编。Cross-Encoder 重排默认关闭：
实测关掉后 top1 不变，却省掉 1GB 模型，改用向量距离门槛。

代码检索是另一套（`code_index.py` + `repo_map.py`）：函数/类切块建向量索引
做语义搜索，先用 repo map 符号骨架看项目结构，再语义搜细节。
两套索引完全隔离，互不污染。

### 4. 评估体系：怎么相信一个不确定的输出

LLM 输出没法写 `assert x == 3`，所以改成「带标注的样本集 + 通过率」。四层：

| 层 | 解决什么 |
|---|---|
| **样本断言** | 正例反例都要有 —— 只有正例时，「永远返回全部」也能满分 |
| **冻结阈值** | 关键指标下限单独成文件，守卫检查有没有被偷偷放宽 |
| **变异测试** | 故意改坏代码，验证断言确实会红 |
| **真实任务验证** | 离线用假模型，测不出「会不会用工具」，所以要跑真任务 |

一个真实收获：离线 24 个套件全绿时，`create_coding_tools(workspace=...)`
的 workspace 参数其实是失效的 —— 因为离线测试的默认工作区恰好就是项目根。
这个 bug 只有真实任务验证才能发现。

---

## 目录结构

```
src/                    核心代码
├── agent_mvp.py        主程序：模型、工具、Agent 组装、对话循环
├── server.py           本地 HTTP 后端（桌面 app 用）
├── policy.py           模式与权限（计划/执行 × 只读/工作区/完全）
├── context_manager.py  决定「这一轮模型看到什么」
├── cold_store.py       冷存储：对话历史的向量索引
├── code_index.py       代码库的向量索引
├── repo_map.py         项目骨架：符号索引 + 重要度排序
├── hybrid_retrieval.py BM25 + RRF + 冲突检测
└── tools/              文件 / 终端 / git 工具

evals/                  评估（24 个套件）
├── run_evals.py        调度入口
├── suites/             一个文件一个套件
├── support/            阈值冻结、沙箱、假 LLM 服务
└── data/               带标注的测试样本

scripts/                命令行工具（建索引、真实任务验证）
web/                    前端（单文件 HTML，无构建链）
```

---

## 快速开始

```powershell
# 1. 建环境
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 配置（只写这一行）
echo "DEEPSEEK_API_KEY=sk-你的key" > .env

# 3. 启动
.\venv\Scripts\python.exe src\server.py
```

首次运行会下载 embedding 模型（约 91 MB）到 `.models/`。

**系统要求**：Windows + Git Bash（agent 通过 `bash -lc` 执行命令，
没有 bash 时不会退回 PowerShell）。

跑一遍评估：

```powershell
.\venv\Scripts\python.exe evals\run_evals.py
```

---

## 关于这个项目的状态

核心功能已完成，当前以学习复盘为主，不再迭代新功能。它是学习型项目，重点不在替代 Claude Code / Cursor，而在把上下文管理、工具安全边界、混合检索和离线评估四件事从零做一遍并验证。停下来的原因和提炼出的方法论记在 [ARCHIVE.md](ARCHIVE.md)。
