"""从 humanize 真实 bug 修复提取的任务素材。

**每个条目都来自项目历史上真实的修复提交**（括号里是 issue 号），
不是人为注入的假缺陷。

用法：把 `revert` 描述的改动应用到源码上，就还原出「有 bug 的版本」，
而 `test_names` 指向的测试（修复提交里新增的）会失败。
agent 的任务就是让它重新通过。

字段
----
sha         修复提交
issue       issue 编号
title       一句话描述
symptom     **只给现象，不给位置** —— 这是任务难度的来源
src_file    需要修的文件（相对仓库根）
test_file   含判定测试的文件
test_cmd    跑判定测试的命令（{test_file} 会被替换）
revert      把「已修好」改成「有 bug」：[(old, new), ...]
            注意方向：old 是修复后的代码，new 是修复前的代码
why         当年为什么会写成这样（帮助理解，不写进任务提示）
"""

REPO_URL = "https://github.com/python-humanize/humanize"

# **优先用这个下载**，不要 git clone。
# 本机 git 连 443 会超时，但 HTTPS GET 走系统代理能通。
TARBALL_URL = ("https://codeload.github.com/python-humanize/humanize/"
               "tar.gz/refs/heads/main")

REAL_ISSUES = [
    {
        "sha": "ca892b36",
        "issue": 346,
        "title": "intword() 对大数字不进位",
        "symptom": (
            "intword() 在处理特别大的数时不会进位。\n"
            "比如 10**23 - 1 应该显示成 '1.0 septillion'（因为它四舍五入后"
            "正好是下一个单位），但实际显示 '1000.0 septillion'。\n"
            "普通大小的数（1200000 -> '1.2 million'）是正常的。"
        ),
        "src_file": "src/humanize/number.py",
        "test_file": "tests/test_number.py",
        "test_cmd": "python -m pytest {test_file} -q -k intword",
        "test_names": ["test_intword_rounding_rollover", "test_intword_powers"],
        "revert": [
            (
                "    if not largest_ordinal and rounded_value == "
                "powers[ordinal + 1] // power:",
                "    if not largest_ordinal and rounded_value * power "
                "== powers[ordinal + 1]:",
            ),
        ],
        "why": (
            "原来是 `rounded_value * power == powers[ordinal + 1]`。"
            "但 10**22 以上的数用 float 算 `rounded_value * power` 时"
            "会丢精度，两边不再相等，于是进位被静默跳过。"
            "改成比较两个 power 之间的整数比就精确了。"
        ),
    },
    {
        "sha": "392aef70",
        "issue": 295,
        "title": "naturaldelta() 截断年份而非四舍五入",
        "symptom": (
            "naturaldelta() 在算年份的时候是向下取整，不是四舍五入。\n"
            "比如 2.9 年应该显示 '3 years'，实际显示 '2 years'。\n"
            "天、小时这些单位是正常的，只有到了「年」这一档不对。"
        ),
        "src_file": "src/humanize/time.py",
        "test_file": "tests/test_time.py",
        "test_cmd": "python -m pytest {test_file} -q -k naturaldelta",
        "test_names": ["test_naturaldelta_nomonths", "test_naturaldelta"],
        "revert": [
            (
                "    years = round(delta.days / 365)\n"
                "    return _ngettext(",
                "    return _ngettext(",
            ),
        ],
        "why": (
            "原实现直接在 f-string 里用 `delta.days // 365` 之类的方式"
            "算年份，天然是截断。修复是显式 `round()` 一次再格式化。"
        ),
    },
]
