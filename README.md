# AI Agent MVP — 工具调用型编码助手

> 一个从零手写的 LangChain coding agent：用自然语言驱动代码读写、命令执行和
> Git 操作。核心在**上下文管理**与**离线评估体系**两块，不是又一个聊天框。

![Python](https://img.shields.io/badge/Python-3.13-blue)
![LangChain](https://img.shields.io/badge/LangChain-1.4-green)
![eval suites](https://img.shields.io/badge/evals-24%20suites-brightgreen)

---

## 它解决什么问题

主流 coding agent（Claude Code / Cursor）把「该给模型看什么」藏在实现里。
这个项目把那部分拆开做，重点是三个工程问题：

| 问题 | 这里的做法 |
|---|---|
| **上下文会满** | 按 token 预算裁剪而非按轮次，并按消息类型加权 |
| **模型会乱调工具** | 13 个工具带安全边界：路径沙箱、命令黑名单、写前必读 |
| **不确定的输出怎么验证** | 24 个套件的离线评估 + 冻结阈值 + 变异测试 |

---

## 三个值得看的设计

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

### 3. 评估体系：怎么相信一个不确定的输出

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

**已归档（2026-11-10），不再开发。**

它不是可用的工具 —— 论功能比不过 Claude Code / Cursor。作者停下来的原因
和从中提炼的评估方法论，记在 [ARCHIVE.md](ARCHIVE.md)。

保留这个仓库的用途是**留个记录**：一个 AI agent 项目从零到能跑，
过程中哪些设计是必要的、哪些坑必须踩。

---

# 附：原始 README（历史记录，不再更新）

一个从零手写的 LangChain coding agent：能读代码、改代码、跑命令、提交 git。

![GitHub Actions](https://img.shields.io/badge/evals-266%20suites-brightgreen)

---

## 目录结构

```
study/
├── src/                    可执行代码（6,627 行）
│   ├── agent_mvp.py        主程序：模型、工具、Agent 组装、对话循环
│   ├── server.py           桌面 app 的本地 HTTP 后端
│   ├── app_settings.py     设置读写
│   ├── policy.py           **模式与权限**（计划/执行 × 只读/工作区/完全）
│   ├── paths.py            **所有路径常量的唯一来源**
│   ├── context_manager.py  决定「这一轮模型看到什么」
│   ├── cold_store.py       冷存储：对话历史的向量索引
│   ├── code_index.py       代码库的向量索引（与对话索引隔离）
│   ├── repo_map.py         项目骨架：符号索引 + 重要度排序
│   ├── code_chunking.py    按 AST 切分代码
│   ├── chunking.py         按 Markdown 结构切分对话
│   ├── hybrid_retrieval.py BM25 + RRF + 冲突检测
│   ├── rolling_state.py    从工具调用提取会话状态
│   └── tools/              文件 / 终端 / git 工具
│       ├── fs.py
│       ├── shell.py
│       └── git.py
│
├── evals/                  评估（266 个套件）
│   ├── run_evals.py        调度入口
│   ├── suites/             24 个套件，一个文件一个
│   ├── support/            结果收集、阈值、沙箱、假 LLM 服务
│   └── data/               测试数据（cases.py）
│
├── scripts/                给人和 CI 用的命令（357 行）
│   ├── build_code_index.py 建代码索引
│   ├── autopilot.py        无人值守时的单步校验 + 回滚
│   ├── verify_real_tasks.py  **真实任务验证**（真 API，10 个任务）
│   └── (evals/checks/) 退化验证等检查脚本
│
├── web/                    前端（单文件 HTML，无构建链）
├── tasks/                  交给 AI 执行的任务卡
├── .agent_data/            运行时数据（会话历史 / 索引 / 状态）
├── .models/                本地模型缓存（91 MB）
│
├── AGENTS.md               **给 AI 助手看的项目说明**（自动加载）
├── agent.md                给**人**看的开发规范
├── ARCHITECTURE.md         完整设计说明（25 节，含所有实测数据）
├── README.md               本文件
├── run_app.bat             双击启动桌面 app
└── requirements.txt
```

> **为什么 `src/` 和 `scripts/` 是平级目录**：`scripts/` 是给人和 CI
> 跑一次的命令；`src/tools/` 是 agent 运行时自己调用的工具。两者不是一回事。

---

## 环境要求

| 项 | 要求 |
|---|---|
| 系统 | **Windows**（Linux/macOS 未验证） |
| Python | 3.11+ |
| Shell | **Git Bash**（必需）· [下载](https://git-scm.com/download/win) |
| 网络 | 能访问 `api.deepseek.com` |

> **为什么必须 Git Bash**：agent 通过 `bash -lc` 执行命令。
> 没有 bash 时**不会**退回 PowerShell —— 模型按 bash 语法写
> `./venv/Scripts/python.exe`，PowerShell 不认，会反复失败。
> 所以启动时直接报错并给出安装链接。

---

## 安装

```powershell
cd D:\path\to\study

# 1. 建虚拟环境
python -m venv venv

# 2. 装依赖
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

首次运行会下载 embedding 模型（约 **91 MB**）到 `.models/`。
连不上 HuggingFace 时见下方「离线环境」。

---

## 配置

创建 `.env`（**不要提交到 git**）：

```
DEEPSEEK_API_KEY=sk-你的真实key
```

**只写这一行赋值**。不要在注释里写 `# DEEPSEEK_API_KEY=sk-xxx` 这样的示例 ——
评估集里有一条检查会区分「注释里的示例」和「真正的赋值」，
但其他工具可能不会，容易误导。

---

## 运行

### 桌面 app（推荐）

双击 `run_app.bat`。首次运行会自动建 venv、装依赖，然后打开浏览器。

或者手动启动：

```powershell
.\venv\Scripts\python.exe src\server.py
```

然后在设置页填你自己的 LLM 接口（DeepSeek / OpenAI / Ollama 都行，
只要是 OpenAI 兼容的 `base_url` + `api_key` + `model`）。

### 命令行

```powershell
.\venv\Scripts\python.exe src\agent_mvp.py
```

启动后会问：

```
请输入 user_id：alice          ← 你自己定，用于区分不同用户
请输入 session_id：s1          ← 你自己定，用于区分不同会话
```

然后用自然语言下任务：

```
请输入问题：把 auth.py 里的 token 过期时间从 1h 改成 24h，然后跑测试
```

---

## 工作区

agent **默认管理自己所在的目录**（即项目根）。

要用它改别的项目，设环境变量：

```powershell
$env:AGENT_WORKSPACE = "D:\your\other\project"
```

> ⚠️ 如果你用 `pip install` 把它装进 `site-packages`，
> 程序会**拒绝启动**并提示你设 `AGENT_WORKSPACE` ——
> 否则它会试图去改第三方库目录。

沙箱会拒绝访问：`.env`（含密钥）、`.git/`、`.models/`、`.venv/`、
`.agent_data/`、`*.db`。

---

## 数据存在哪

全部在工作区的 `.agent_data/` 下：

| 文件 | 内容 |
|---|---|
| `agent.db` | 会话历史（Checkpoint）+ 长期记忆 |
| `cold.db` | 可检索的历史副本（对话向量索引） |
| `rolling.db` | 会话状态（改过哪些文件、跑过哪些命令） |
| `code_index.db` | 代码库语义索引（`search_code` 用） |

> 早期版本这些文件在根目录。首次启动会**自动迁移**。

---

## 可用工具（13 个）

| 工具 | 作用 |
|---|---|
| `read_file` | 读文件（带行号，可分段） |
| `list_files` | 列目录 |
| `search_files` | 按内容搜（正则） |
| `glob_files` | 按文件名找（`*.py` / `**/*.py`） |
| `search_code` | **语义**找代码（自然语言，需先建索引） |
| `project_map` | 看**项目骨架**（所有文件 + 类/函数签名） |
| `write_file` | 创建或覆盖（覆盖前必须先读） |
| `patch_file` | 精确替换（需先读，`old` 必须唯一） |
| `run_command` | 执行 shell 命令 |
| `git_status` / `git_diff` | 看改动 |
| `git_commit` | 提交（需确认） |
| `git_restore` | 回退未提交改动 |

**没有删除工具**，也**没有 push** —— 这两个都必须由人来做。

### 四个「找东西」的工具怎么选

按「你已经知道多少」排序：

| 你知道什么 | 用哪个 |
|---|---|
| **什么都不知道**（刚接触项目） | `project_map` |
| 只有模糊描述（"哪里处理重试"） | `search_code` |
| 文件名模式 | `glob_files` |
| 具体字符串 / 正则 | `search_files` |

`project_map` 直接可用，不需要索引。它给的是**骨架**：
所有 Python 文件 + 类/函数签名 + 文档首行，默认 4000 token 预算。

```
project_map(focus="检索")     ← 关注某方面时，命中的标 ★
project_map(token_budget=8000) ← 项目大时给多点
```

`search_code` 要先建索引（约 20 秒，不在启动时做）：

```powershell
.\venv\Scripts\python.exe scripts\build_code_index.py
```

不建也能用，只是 `search_code` 会明确提示你还没建 ——
而不是静默返回空结果（那会让模型以为功能坏了）。

---

## 模式与权限

顶栏有两个开关，**两层、正交**：

| 模式 mode | 含义 |
|---|---|
| `执行模式` | 正常执行。改什么由下面的权限决定 |
| `计划模式` | **只读、不落盘**。能读能搜、能跑只读命令；写操作会被拒绝并提示「先给方案」 |

| 权限 permission | 写文件 | 非只读命令（`rm`、`git reset`） | 只读命令 |
|---|---|---|---|
| `只读` | 拒绝 | 拒绝 | 放行 |
| `工作区修改` | 要确认 | 要确认 | 放行 |
| `完全权限` | 自动放行 | **仍要确认** | 放行 |

三点说明：

1. **`run_command` 纳入了管辖**。改造前它完全不在审批表里，而它才是权限最大的工具
   （`rm -rf`、`git reset --hard`、`pip install` 都走它）。现在只读模式下它会被拦。
2. **完全权限只放行写文件，不放行命令**。「完全权限」想表达的是「别老问我改文件」，
   不是「随便跑命令」。确实要免确认时用单次「本轮全部同意」。
3. **门禁在工具层**，不只在中间件。CLI、评估集、任何直接调 `create_coding_tools()`
   的入口都走同一套规则 —— 否则就会出现「某个入口忘了接，环境看起来全绿」。
   拒绝对模型是可见的工具错误（带可执行的下一步），不是静默成功。

---

## 工作区

### 切换与选择

设置页的「浏览」会打开一个**独立的目录选择器**（像 Windows 的「选择文件夹」）：

- 打开先列出**盘符与常用位置**（桌面 / 文档），不用自己敲路径
- 路径栏可直接输入，回车前往
- 每层有「上一级」，子目录带 **`git` 标记**（一眼看出哪些是项目）
- 当前目录会显示**是否可写** —— 选到只读目录（Program Files、网络盘）当场提示，
  不用等到保存才报错
- 底部有**最近用过的工作区**（最多 8 个，服务端自动维护）

### 会话按工作区分组

每个工作区的数据存在自己的 `.agent_data/agent.db`，所以切工作区后
**旧会话仍在磁盘上**，只是不在当前库里。左侧会话栏因此**按工作区分组**：

- 当前工作区默认展开，其他工作区默认收起（点击分组头可切换，状态会记住）
- 非当前工作区的会话以只读形式显示，点击会提示「切到那个工作区后才能打开」
  —— 而不是点了没反应

---

## 写操作确认

改文件前会暂停等你确认：

```
放行？[y=同意 / n=拒绝 / a=本轮全部同意 / x=本轮全部拒绝]
```

改多个文件时用 `a`，省得反复按。

---

## 评估

### 1. 离线评估（改完代码就跑）

```powershell
.\venv\Scripts\python.exe evals\run_evals.py
```

**266 个套件**，不联网，约 165 秒跑完（首次加载模型较慢）。
返回非 0 说明有退化。

关键设计：**每条断言都验证过「破坏代码后它会变红」**。
只测通过路径的断言等于没有断言。

### 2. 其他离线检查

```powershell
# 文档一致性（章节号、套件编号、工具表与实现是否一致）
.\venv\Scripts\python.exe evals\checks\eval_docs.py

# 证明「故意退化能被抓住」——会在副本里跑 5 次全量评估
.\venv\Scripts\python.exe evals\checks\verify_regression_catches.py

# 反证真实任务的判定「能区分做没做」（不花钱）
.\venv\Scripts\python.exe evals\checks\verify_task_checks.py
```

### 3. 真实任务验证（要真 API，花钱）

**离线评估通过 ≠ 能干活。** 前者测的是「给定工具调用，流程对不对」，
后者要模型自己判断读哪个文件、改哪一行、怎么验证。

```powershell
# 18 个任务：修 bug / 加函数 / 修 import / 跨文件改名 / 写测试 / 多文件重构
.\venv\Scripts\python.exe scripts\verify_real_tasks.py

# 先跑 3 个试试（省钱）
.\venv\Scripts\python.exe scripts\verify_real_tasks.py --limit 3
```

每个任务在**独立沙箱**里跑，跑完删除，不碰真实项目。
实测：**18/18 通过**，平均 12 秒/任务。

三个大规模任务（16 / 15 / 8 个文件）也都通过 —— 但耗时反而低于
单文件的 `implement_spec`。说明**指令清晰度**比文件数更影响难度：
「给三个 store 各加一行日志」比「实现这四个方法，注意边界条件」好执行。

> 这个验证抓到过一个离线评估看不见的真 bug：
> `create_coding_tools(workspace=...)` 的 `workspace` 参数完全无效，
> agent 改不到沙箱里的文件。默认工作区恰好是项目根，所以离线全绿。

### 4. 真项目 issue 验证（最接近实际用法）

上面 18 个任务都是我构造的小项目。**真项目不一样**：有历史包袱、
命名不是我选的、bug 是真实发生过的。

这个脚本在 [python-humanize](https://github.com/python-humanize/humanize)
上重跑它的历史 bug（issue #346 / #295）：

```powershell
.\venv\Scripts\python.exe scripts\verify_real_issues.py
```

做法是：把上游的修复**回退**掉，让 agent 重新修，判定用**项目自己的测试**。

前两步很关键，缺一个这个验证就不可信：

1. 回退后**必须先确认测试失败** —— 否则 bug 没复现，任务无效
2. 修完**必须确认没弄坏其他测试** —— 否则可能只是让某个断言变绿

实测：**2/2 通过**（85 秒 / 90 秒）。判定可信度由
`evals/checks/verify_issue_judgment.py` 反证（不花 API 钱）：

- 不回退 → 测试通过（判定没坏）
- 回退不修 → 必须失败
- 用「抄近路」的方式修 → **整个测试文件**必须抓住

> 真实任务里 agent 的耗时明显更高：85~90 秒，而构造任务是 3~40 秒。
> 真项目要读更长的文件、跨越 i18n/类型标注等干扰，成本是真实的。
>
> **一个容易误判的坑**：agent 在 bash 里用的是全局 `python`，
> 而判定测试如果用 venv 的 `python`，两边装的包不同 ——
> 会出现「agent 花 9 轮反复 pip install 装依赖，最后轮数耗尽」，
> 看起来像不会修，其实是环境不对等。
> 修法是给全局 python 装齐依赖，且判定也用**同一个解释器**。
> 修完之后同一个任务从 655 秒失败变成 90 秒通过。

---

## 离线环境

连不上 HuggingFace 时 embedding 模型下载会失败。两种办法：

1. **手动放置**：把 `BAAI/bge-small-zh-v1.5` 放进
   `.models/fastembed_cache/`（从能上网的机器复制整个缓存目录）
2. **接受降级**：向量检索不可用时退回**纯关键词检索**，
   启动时会打印警告，功能仍可用但语义召回弱一些

---

## 已知限制

| 项 | 说明 |
|---|---|
| **只支持 Windows** | Linux/macOS 需自行验证 |
| **重排默认关闭** | 省掉 1077 MB 模型。实测关掉后 top1 准确率不变 |
| **无删除工具** | 改错了用 `git_restore` 回退 |
| **单文件为主** | 上下文预算 838K tokens，但大范围重构仍容易漏 |
| 沙箱非隔离 | 路径限制 + 命令黑名单只能降低误伤，不是防恶意 |
| **代码索引只支持 Python** | 用 `ast` 解析；其他语言需引入 tree-sitter |
| **代码索引要手动建** | 约 20 秒，不在启动时做 |
| 语义检索有误召回 | 实测 6 条无关查询漏 1 条（小模型的距离区间与正例重叠） |
| **真实任务 18 个全通过** | 含 3 个大规模任务（最多 16 文件）。但都是人工构造的小项目 |
| **完全权限也不放行命令** | 它想表达「别老问我改文件」，不是「随便跑命令」。`rm` 仍会确认 |
| **二进制检测靠启发式** | 扩展名白名单 + 前 4KB 内容嗅探。刻意偏向「当文本处理」，因为误判成文本的代价（模型读到乱码）比误判成二进制（改用 shell 读）更高 |
| **200 轮对话才 132K tokens** | 默认阈值 838K 要近千轮才触发压缩。所以长对话测试必须显式调小阈值，否则测不到压缩 |
| **评估全量约 150 秒** | 其中 `desktop_app` 套件占 ~50 秒（每个用例起一次 uvicorn），`code_retrieval` 占 ~26 秒（建索引） |
| **未配置时首次启动** | 会弹引导页教填 `base_url` / `model` / `api_key`；点「稍后再说」后本次会话不再弹 |

---

## 文档

| 文件 | 给谁看 | 内容 |
|---|---|---|
| `README.md` | 人 | 安装、运行、工具清单（本文件） |
| `ARCHITECTURE.md` | 人 | 完整设计说明，25 节，含所有实测数据 |
| `agent.md` | 人 | 开发规范：32 条踩坑记录 |
| `AGENTS.md` | **AI 助手** | 项目约定，启动时自动加载进 system prompt |
| `evals/README.md` | 人 | 评估集怎么加样本 |
| `tasks/` | AI 助手 | 交给 AI 执行的任务卡（含无人值守规范） |
