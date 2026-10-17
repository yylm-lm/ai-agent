1.每次写完代码都要写测试方法,通过后再删除测试代码并提交git
   - 例外：**模糊行为**（召回准不准、上下文够不够、错误恢复对不对）的测试
     要**常驻**，放进 `evals/`，不删。这类行为没有唯一正确答案，测试就是规格书。
     纯逻辑（版本号、边界值）照旧测完即删。
   - 加样本后必须验证「评估集能失败」：故意破坏对应代码，确认 `evals/run_evals.py`
     返回非 0。否则该样本没覆盖到，是假的保护。
2.每一次对代码进行修改都要提交到git仓库,方便管理代码
3.每一次对代码进行修改都要同步更新文档（至少维护 ARCHITECTURE.md）：结构/流程/模块职责/配置有变时写清；文档与代码同一批提交
4.改动下列任何一处后，先跑 `.\venv\Scripts\python.exe evals\run_evals.py` 再提交：
   `recall` / `prune` / `build_view` / 压缩阈值 / `on_tool_error` / `MemoryStore` /
   工具定义 / 依赖版本。
   它不联网、几秒跑完；返回非 0 说明有退化。
5.依赖一律用项目 venv（`.\venv\Scripts\python.exe`），不要用系统全局 Python。
   新增依赖要同步更新 `requirements.txt`（**必须纯 ASCII**，中文注释会让
   `pip install -r` 在 GBK 环境直接报错）。
6.上下文压缩**只能改本轮视图**，绝不改写 Checkpoint。
   若某改动需要写 state（如换用框架的 SummarizationMiddleware），
   先想清楚会不会破坏「全量可回溯」，并在文档里写清取舍。
