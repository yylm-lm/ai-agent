"""A2/A4：代码检索样本。

判定方式：**文件必须对 + 关键词必须出现**。
不用精确函数名，因为同一件事常有多个正确实现
（回退既有 git_restore 也有 cmd_rollback），
用函数名判定等于测「我有没有猜中某一个实现」。

格式：
    (查询, 期望文件（单个或元组）, 期望关键词集合, 说明)
"""

CODE_RETRIEVAL_CASES = [
    ("怎么把对话切成父子块", "chunking.py",
     {"split_children", "Turn", "Child", "父子"}, "实现细节"),
    ("向量检索在哪里", "cold_store.py",
     {"retrieve_turns", "ColdStore", "retrieve"}, "核心函数"),
    ("怎么写文件", "src/tools/fs.py",
     {"write_file"}, "功能描述"),
    ("精确替换文件内容", "src/tools/fs.py",
     {"patch_file"}, "功能描述"),
    ("按文件名查找", "src/tools/fs.py",
     {"glob_files"}, "功能描述"),
    ("执行终端命令", "src/tools/shell.py",
     {"run_command", "ShellTools"}, "功能描述"),
    ("提交 git 改动", "src/tools/git.py",
     {"git_commit"}, "功能描述"),
    # 「回退」有两个实现，都算对
    ("改错怎么回退", ("src/tools/git.py", "scripts/autopilot.py"),
     {"git_restore", "git_commit", "cmd_rollback", "rollback"},
     "间接描述"),
    ("上下文压缩什么时候触发", "context_manager.py",
     {"should_summarize", "prepare", "SUMMARIZE"}, "概念查询"),
    ("热窗口怎么裁剪", "context_manager.py",
     {"prepare", "build_budgeted_view", "hot_window"}, "概念查询"),
    ("工具在哪里注册", "agent_mvp.py",
     {"create_coding_tools"}, "位置查询"),
    ("滚动状态怎么记录", "rolling_state.py",
     {"RollingState", "update_from_messages"}, "概念查询"),
    ("BM25 怎么实现", "hybrid_retrieval.py",
     {"BM25"}, "概念查询"),
    ("RRF 融合", "hybrid_retrieval.py",
     {"rrf_fuse", "RRF"}, "概念查询"),
    ("按语法树切分代码", "code_chunking.py",
     {"split_code", "_split_body_chunks", "CodeUnit"}, "实现细节"),
    ("代码索引怎么建", ("code_index.py", "tools/build_code_index.py"),
     {"CodeIndex", "index_code", "build_code_index"}, "实现细节"),
    # 只知现象不知名称。
    #
    # 注意：查询必须描述**当前代码能回答的问题**，且要具体到能区分。
    # 两次踩坑记录：
    #   1. 「为什么对话会丢历史」——描述的是已修掉的旧行为，代码里没有实现
    #   2. 「上下文快满了怎么办」——「上下文」这个词在 read_file/write_file
    #      的文档里都有（它们讲的是「上下文窗口」），于是命中了文件工具
    # 好样本要能指向**唯一的行为**，而不是一个到处都出现的名词。
    ("对话长度接近上限时做什么", "context_manager.py",
     {"summarize", "SUMMARIZE", "should_summarize"}, "只知现象"),
    ("预算用完怎么处理", "context_manager.py",
     {"budget", "prepare", "build_budgeted_view"}, "只知现象"),
    ("工具报错怎么自愈", "agent_mvp.py",
     {"on_tool_error", "ToolError", "recoverable"}, "只知现象"),
    ("检索结果怎么合并", "hybrid_retrieval.py",
     {"rrf", "RRF", "fuse"}, "概念查询"),
]

# 达标线
CODE_TOP1_MIN = 0.80
CODE_TOP3_MIN = 0.95
