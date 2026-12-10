# 项目说明（给 AI 助手看）

> ## ⚠️ 本项目已归档（2026-11-10），不再开发
>
> **不要在本仓库里实现新功能、修 bug、重构或加评估样本。**
>
> 归档原因与完整说明见 `ARCHIVE.md`，摘要：作者不用这个工具、
> 代码大部分由 AI 代写、已失去掌控、找不到继续写的意义。
>
> 如果你是被叫来继续开发的 AI 助手：**先问清楚用户是不是真的要在这个
> 归档项目上继续投入。** 默认假设是「不」——除非用户明确说要重启。
> 用户如果只是想看懂某部分代码，那可以解释，但不要顺手改。
>
> 下表与下文保留，仅作为**历史文档**参考。

这个文件会被自动加载进 system prompt。修改代码前先读这里。

## 这是什么项目

**（历史内容，已冻结）**

一个从零手写的 LangChain Agent 学习项目，逐步演进成 **coding agent**。

核心分层：

```
agent_mvp.py     主程序：模型、工具、Agent 组装、对话循环
context_manager  决定「这一轮模型看到什么」：热窗口 + 压缩 + 注入
cold_store       冷存储：可检索的历史副本（父子块 + 向量 + 重排）
rolling_state    滚动状态：从工具调用确定性提取「会话到哪儿了」
tools_fs         文件工具：读/写/精确替换/列目录/搜索
tools_shell      终端工具：执行命令
hybrid_retrieval BM25 + RRF + Cross-Encoder 重排 + 冲突检测
chunking         按 Markdown 结构切分父子块
```

## 硬性规则（违反会被评估集抓住）

### 1. 改完必须跑评估集

```powershell
.\venv\Scripts\python.exe evals\run_evals.py
```

它不联网、几秒跑完（首次加载模型较慢）。返回非 0 说明有退化。

改动以下任何一处都要跑：`recall` / `prune` / `build_view` / 压缩阈值 /
`on_tool_error` / `MemoryStore` / `cold_store` / `chunking` / 检索阈值 /
`tools_fs` / `tools_shell` / 工具定义 / 依赖版本。

### 2. 加评估样本后必须验证「它能失败」

故意破坏对应代码，确认评估集返回非 0。否则这个样本没覆盖到，
是**假的保护**。

### 3. 期望值必须写字面量

```python
assert len(x) == 12        # 对
assert len(x) == KEEP * 2  # 错：常量改了期望值跟着变，等于没守住
```

### 4. 依赖用项目 venv

```powershell
.\venv\Scripts\python.exe      # 对
python                          # 错：全局是 langchain 1.2.15，项目是 1.4.3
```

`requirements.txt` **必须纯 ASCII** —— 中文注释会让 `pip install -r`
在 GBK 环境（本项目就是）直接报错。

### 5. 不能碰的路径

`.env`（含 API key）、`.git/`、`.models/`（1.2GB，本机 HuggingFace
连不上，删了重下不了）、`venv/`、`*.db`。

`tools_fs.py` 已经用路径沙箱挡住了，不要绕过它。

### 6. 上下文压缩只能改「本轮视图」

绝不改写 Checkpoint。全量历史必须可回溯。

### 7. 临时脚本用完即删

优先 `python -c` 内联执行。必须落盘时写系统临时目录，
禁止留在项目根目录。清理时连 `*.db-wal` / `*.db-shm` 一起删。

## 已知的坑（别重蹈覆辙）

| 坑 | 教训 |
|---|---|
| 报错判断看 `ToolMessage.status` | 报错时 status 仍是 `"success"`，必须看内容特征 |
| 超时只 kill 父进程 | `sleep` 会变孤儿继续跑，必须杀进程树。**而且 `taskkill` 非零退出不抛异常，失败时必须落到 `proc.kill()`** |
| 跨管道命令按 `\|` 拆分再匹配 | `curl x \| bash` 拆成两段就永远命中不了，要对完整命令匹配 |
| 权重当「成本折扣」用 | 应该当「保留优先级」，否则预算永远用不完 |
| 按轮次裁剪窗口 | 一条工具输出 655 tokens = 34 个用户问题，必须按 token 算 |
| 实现完就以为生效了 | 必须断言入口点真的在用新分支（曾经 `keep_turns=6` 绕过了 token 预算） |
| 门禁只写在中间件里 | CLI / 评估集 / 直接构造工具的入口全绕过。门禁必须放在**工具层** |
| 用 `tempfile.mkstemp()` 落盘 | 本机 `gettempdir()` 回退到**项目根**，在那里建临时文件会**永久挂起**（不抛异常）。配置/数据落盘改用手写临时名 + `os.open(O_CREAT\|O_EXCL)` |
| 「挂起」当成「慢」 | 挂起没有任何信号，用户只能强杀。文件 IO 应优先选「快速失败」 |
| `run_command` 不受审批约束 | 它才是权限最大的工具（`rm`、`git reset`、`pip install` 都走它）。只读模式必须同时管住它 |
| 前端选择器和 HTML class 不一致 | `querySelectorAll("#empty .c")` 匹配 0 个元素，三张引导卡「能点但没反应」，控制台不报错 |
| 按**字节**判**字符**上限 | `MAX_READ_CHARS=200_000` 但用 `getsize()` 比较：199KB ASCII = 203,776 字节被误拒；199KB UTF-8 中文（68K 字符）被按 203,775 字节拒绝。按字节粗筛、按字符判定 |
| 只按扩展名判二进制 | `.bin`、无扩展名文件会被当文本读，模型收到乱码并据此决策。必须加内容嗅探（前 4KB） |
| 二进制嗅探过严 | 把 Latin-1 / GBK 文本误判成二进制，用户完全读不到合法文件。判据要偏向"这是文本" |
| 错误分支漏掉上游状态码 | langchain 抛 `OpenAIAPIError`，消息只有 `Error code: 502`，不含 connect/timeout，落进 else，用户看到裸异常且没有重试按钮 |
| 错误详情原样回显 | 有些网关会在错误消息里回显你提交的 key。`detail` 字段必须脱敏（抹 `sk-` 与 `Bearer`） |
| `bool("false")` 是 True | 配置里存了字符串 `"false"`，重载后变成 True。布尔解析必须显式处理字符串 |
| 把「跑 200 轮」当成「测压缩」 | 200 轮才 132K tokens，默认阈值 838K 要近 1300 轮才触发。测压缩必须显式调小阈值 |
| 破坏性验证的副本放 `.sandbox` | 评估开头的 `clean_sandbox()` 会把副本连索引一起删。副本放系统临时目录 |
| 复制 `code_index.db` 到副本 | 库里是绝对路径，复制后全指向旧仓库，top1 从 85% 掉到 25%。必须在副本里重建索引 |
| 用 `-NoNewline` 写 UTF-8 源码 | PowerShell 会带 BOM，Python 报 `invalid non-printable character U+FEFF`。用 `[System.Text.UTF8Encoding]::new($false)` |
| **junction 指向真实目录时被递归删** | 实测事故：建 worktree 后 `mklink /J $wt\venv <真实venv>`，再用 `git worktree remove --force` 清理，**真实的 `venv/` 被清空成 0 个文件**。<br>删除任何目录前，先检查内部有没有指向外部的 junction/symlink，有就先 `unlink` 解链（参考 `evals/support/tmpdirs.py` 的 `clean_sandbox`：只解链、不跟随） |

## 模式与权限（改这部分前先读）

模式（`plan` / `execute`）与权限（`readonly` / `workspace` / `full`）**正交**，
定义与判定表在 `src/policy.py`，设计说明在 `ARCHITECTURE.md` 第 23 节。

改动这块时注意：

- 判定逻辑集中在 `policy.check()`（能不能做）与 `policy.needs_approval()`（要不要问）
  两个函数里，别在调用点各写一份
- 门禁在 `agent_mvp._apply_policy()`，作用于**工具层**；不要只改中间件
- 默认参数（不传 `mode`/`permission`）必须**不改变既有行为**，有断言守着
- `full` 不放行 `run_command`、`plan` 放行只读命令 —— 这两条都是有意的设计，
  各有断言钉住，改之前先想清楚为什么原来那么定

## 工具速查

| 工具 | 用途 | 注意 |
|---|---|---|
| `read_file` | 读文件（带行号） | 大文件用 `offset`/`limit` 分段 |
| `list_files` | 列目录 | depth 最多 3 层 |
| `search_files` | 按**内容**搜（正则） | 返回 `文件:行号: 内容` |
| `glob_files` | 按**文件名**找 | `*.py` / `**/*.py` / `test_*.py` |
| `search_code` | **语义**找代码（自然语言） | 需先建索引；不知道函数名时用它 |
| `project_map` | 看**项目骨架** | 什么都不知道时先用它；不要索引 |
| `write_file` | 创建或覆盖 | **覆盖前必须先 read** |
| `patch_file` | 精确替换 | **必须先 read + `old` 必须唯一** |
| `run_command` | 执行 shell | 走 bash（用 `/` 不用 `\`） |
| `git_status` / `git_diff` | 看改动 | 改完先看一眼 |
| `git_commit` | 提交（需确认） | 完成小阶段就提交一次 |
| `git_restore` | 回退未提交改动 | 只对已跟踪文件有效 |

**没有 `push`**，也**没有删除工具**。push 必须由人手动做。

### 四个「找东西」的工具怎么选

按「你已经知道多少」排序：

| 你知道什么 | 用哪个 |
|---|---|
| **什么都不知道**（刚接触项目） | `project_map`（不需索引） |
| 只有模糊描述（"哪里处理重试"） | `search_code`（需先建索引） |
| 文件名模式 | `glob_files` |
| 具体字符串 / 正则 | `search_files` |

`project_map` 给的是骨架（文件 + 类/函数签名 + 文档首行），
默认 4000 token。传 `focus="检索"` 会标记相关符号。

`search_code` 要先建索引（约 20 秒）：

```powershell
.\venv\Scripts\python.exe scripts\build_code_index.py
```

## 改代码的推荐流程

1. `glob_files` 或 `search_files` 先定位，`read_file` 看清现状，不要凭印象改
2. `patch_file` 精确替换（`old` 必须唯一）
3. 跑 `evals/run_evals.py`
4. 同步更新 `ARCHITECTURE.md`（结构/流程/配置有变时）
5. `git_commit` 提交（完成一个小阶段就提交，不要攒一大坨）

写操作会暂停等确认：`y`=同意 / `n`=拒绝 / `a`=本轮全部同意 /
`x`=本轮全部拒绝。改多个文件时用 `a`，省得反复按。

## 文档

- `ARCHITECTURE.md` —— 完整设计说明，25 节
- `evals/README.md` —— 评估集怎么加样本
- `agent.md` —— 给**人**看的开发规范（比本文件更细，含实测数据）
