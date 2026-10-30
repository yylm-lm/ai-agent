# Agent MVP（Windows 版）

一个从零手写的 LangChain coding agent，能读代码、改代码、跑命令、提交 git。

## 环境要求

| 项 | 要求 |
|---|---|
| 系统 | **Windows**（Linux/macOS 未验证） |
| Python | 3.11+ |
| Shell | **Git Bash**（必需）· [下载](https://git-scm.com/download/win) |
| 网络 | 能访问 `api.deepseek.com` |

> **为什么要 Git Bash**：agent 通过 `bash -lc` 执行命令。
> 没有 bash 时**不会**退回 PowerShell —— 模型按 bash 语法写
> `./venv/Scripts/python.exe`，PowerShell 不认，会反复失败。
> 所以启动时直接报错并给出安装链接。

## 安装

```powershell
cd D:\path\to\agent-mvp

# 1. 建虚拟环境
python -m venv venv

# 2. 装依赖
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

首次运行会下载 embedding 模型（约 **91 MB**）到 `.models/`。
如果连不上 HuggingFace，见下方「离线环境」。

## 配置

创建 `.env` 文件（**不要提交到 git**）：

```
DEEPSEEK_API_KEY=sk-你的真实key
```

## 运行

```powershell
.\venv\Scripts\python.exe agent_mvp.py
```

启动后会问：

```
请输入 user_id：alice          ← 你自己定，用于区分不同用户
请输入 session_id：s1          ← 你自己定，用于区分不同会话
```

然后就可以用自然语言下任务了：

```
请输入问题：把 auth.py 里的 token 过期时间从 1h 改成 24h，然后跑测试
```

## 工作区

agent **默认管理自己所在的目录**（也就是你放 `agent_mvp.py` 的那个文件夹）。

要用它改别的项目，设环境变量指定：

```powershell
$env:AGENT_WORKSPACE = "D:\your\other\project"
```

> ⚠️ 如果你用 `pip install` 把它装进 `site-packages`，
> 程序会**拒绝启动**并提示你设 `AGENT_WORKSPACE` ——
> 否则它会试图去改第三方库目录。

沙箱会拒绝访问：`.env`（含密钥）、`.git/`、`.models/`、`venv/`、`*.db`。

## 数据存在哪

全部在 `.agent_data/`（工作区下）：

| 文件 | 内容 |
|---|---|
| `agent.db` | 会话历史（Checkpoint）+ 长期记忆 |
| `cold.db` | 可检索的历史副本（向量索引） |
| `rolling.db` | 会话状态（改过哪些文件、跑过哪些命令） |

> 早期版本这些文件在根目录。首次启动会**自动迁移**到 `.agent_data/`，
> 原件保留（确认无误后可手动删除）。

## 可用工具

| 工具 | 作用 |
|---|---|
| `read_file` | 读文件（带行号，可分段） |
| `list_files` | 列目录 |
| `search_files` | 按内容搜（正则） |
| `glob_files` | 按文件名找（`*.py` / `**/*.py`） |
| `search_code` | **语义**找代码（自然语言，需先建索引） |
| `write_file` | 创建或覆盖 |
| `patch_file` | 精确替换（需先读，`old` 必须唯一） |
| `run_command` | 执行 shell 命令 |
| `git_status` / `git_diff` / `git_commit` / `git_restore` | git 操作 |

**没有删除工具**，也**没有 push** —— 这两个都必须由人来做。

### 三个「找东西」的工具

| 你知道什么 | 用哪个 |
|---|---|
| 具体字符串 / 正则 | `search_files` |
| 文件名模式 | `glob_files` |
| 只有模糊描述（"哪里处理重试"） | `search_code` |

`search_code` 要先建索引（约 20 秒，不在启动时做）：

```powershell
.\venv\Scripts\python.exe tools\build_code_index.py
```

不建索引也能用，只是 `search_code` 会提示你还没建。

## 写操作确认

改文件前会暂停等你确认：

```
放行？[y=同意 / n=拒绝 / a=本轮全部同意 / x=本轮全部拒绝]
```

改多个文件时用 `a`，省得反复按。

## 离线环境

如果连不上 HuggingFace，embedding 模型下载会失败。
两种办法：

1. **手动放置模型**：把 `BAAI/bge-small-zh-v1.5` 放进
   `.models/fastembed_cache/`（从能上网的机器复制整个缓存目录）
2. **接受降级**：向量检索不可用时会退回**纯关键词检索**，
   启动时会打印警告，功能仍可用但语义召回弱一些

## 评估集

改完代码跑一遍，确认没有退化：

```powershell
.\venv\Scripts\python.exe evals\run_evals.py
```

184 个套件，不联网，几十秒跑完（首次加载模型较慢）。
返回非 0 说明有退化。

## 已知限制

| 项 | 说明 |
|---|---|
| **只支持 Windows** | Linux/macOS 需自行验证（代码里 bash 路径是跨平台的） |
| **重排默认关闭** | 省掉 1077 MB 模型。实测关掉后 top1 准确率不变 |
| **无删除工具** | 改错了用 `git_restore` 回退 |
| **单文件为主** | 上下文预算 838K tokens，但大范围重构仍容易漏 |
| 沙箱非隔离 | 路径限制 + 命令黑名单只能降低误伤，不是防恶意 |
| **代码索引只支持 Python** | 用 `ast` 解析；其他语言需引入 tree-sitter |
| **代码索引要手动建** | 约 20 秒，不在启动时做；不建则 `search_code` 不可用 |
| 语义检索有误召回 | 实测 6 条无关查询漏 1 条（小模型的距离区间与正例重叠） |

## 文档

- `ARCHITECTURE.md` —— 完整设计说明（21 节，含所有实测数据）
- `AGENTS.md` —— 给 AI 助手看的项目说明（自动加载）
- `agent.md` —— 给人看的开发规范
- `evals/README.md` —— 评估集怎么加样本
