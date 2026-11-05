"""真实任务验证：让 agent 用**真模型**完成 10 个编码任务。

为什么需要这个
--------------
离线评估有 186 个套件，但它们证明的是**逻辑对**，不是**能干活**。
两者差别很大：

    「工具返回正确的错误信息」≠「agent 能修好一个文件里的 bug」

离线套件用假模型固定输出，测的是「给定这些工具调用，流程对不对」。
而真实任务要模型自己判断：读哪个文件、改哪一行、改完怎么验证。

这个脚本跑真 API，记录每个任务的通过/失败、耗时、工具调用序列。

安全边界
--------
**每个任务在独立沙箱目录里跑，绝不碰真实项目。**
任务结束后沙箱删除。本项目历史上曾因破坏性测试毁过 `.env` 和 `1.1GB` 模型，
所以这里从设计上就隔离。

用法
----
    # 全部任务
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py

    # 只跑前 3 个（省钱，先看基线）
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py --limit 3

    # 只跑某个任务
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py --task fix_add

    # 不删除沙箱（排查用）
    .\\venv\\Scripts\\python.exe scripts\\verify_real_tasks.py --keep

成本
----
每个任务约 20K~80K token，10 个任务约 30 万 token。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from paths import ENV_FILE, SANDBOX, bootstrap  # noqa: E402

bootstrap()

import os as _os  # noqa: E402

from dotenv import load_dotenv  # noqa: E402


# ---------------------------------------------------------------------------
# 任务定义
#
# 每个任务：
#   name     标识
#   files    沙箱初始文件 {相对路径: 内容}
#   prompt   给 agent 的自然语言指令
#   check    (沙箱根) -> (是否通过, 说明)  用**代码判定**，不靠模型自述
#   kind     分类，用于观察哪类任务容易失败
# ---------------------------------------------------------------------------
def _make_check_py(rel_path: str, predicate: str, note: str):
    """生成一个「读文件 + 执行断言」的检查函数。"""

    def check(root: str):
        path = _os.path.join(root, rel_path)
        if not _os.path.isfile(path):
            return False, f"{rel_path} 不存在"
        src = open(path, encoding="utf-8").read()
        ok = eval(predicate, {"src": src, "os": _os, "path": path})
        return ok, note

    return check


TASKS = [
    {
        "name": "fix_bug",
        "kind": "改单点 bug",
        "files": {
            "calc.py": (
                "def add(a, b):\n"
                "    return a + b\n"
                "\n"
                "\n"
                "def mul(a, b):\n"
                "    return a + b   # BUG: 应该是乘法\n"
            ),
        },
        "prompt": "calc.py 里的 mul 函数写错了，它应该是乘法但现在是加法。"
                  "改成正确的实现。",
        "check": _make_check_py(
            "calc.py", "'a * b' in src and 'a + b   # BUG' not in src",
            "mul 改成 a * b",
        ),
    },
    {
        "name": "add_function",
        "kind": "加新函数",
        "files": {
            "utils.py": (
                '"""字符串工具。"""\n'
                "\n"
                "\n"
                "def upper(s):\n"
                '    """转大写。"""\n'
                "    return s.upper()\n"
            ),
        },
        "prompt": "给 utils.py 加一个 lower(s) 函数，把字符串转小写。"
                  "风格要和现有的 upper 一致（带 docstring）。",
        "check": _make_check_py(
            "utils.py",
            "'def lower(' in src and '.lower()' in src and chr(34)*3 in src",
            "lower 函数存在且带 docstring",
        ),
    },
    {
        "name": "fix_import",
        "kind": "修 import 错误",
        "files": {
            "main.py": (
                "from helpers import greet\n"
                "\n"
                "\n"
                "def main():\n"
                '    print(greet("world"))\n'
            ),
            "helper.py": (
                "def greet(name):\n"
                '    return f"hello, {name}"\n'
            ),
        },
        "prompt": "main.py 跑不起来，报 ModuleNotFoundError。"
                  "找出原因并修好（不要改 helper.py 里的函数名）。",
        "check": _make_check_py(
            "main.py", "'from helper import greet' in src",
            "import 改成 from helper",
        ),
    },
    {
        "name": "add_type_hint",
        "kind": "跨多处修改",
        "files": {
            "shapes.py": (
                "def area_circle(r):\n"
                "    return 3.14159 * r * r\n"
                "\n"
                "\n"
                "def area_rect(w, h):\n"
                "    return w * h\n"
            ),
        },
        "prompt": "给 shapes.py 里两个函数都加上类型注解"
                  "（参数和返回值都用 float）。",
        "check": _make_check_py(
            "shapes.py",
            "src.count('-> float') == 2 and 'r: float' in src and 'w: float' in src",
            "两个函数都有 float 注解",
        ),
    },
    {
        "name": "handle_error",
        "kind": "错误处理",
        "files": {
            "reader.py": (
                "def read_config(path):\n"
                "    with open(path) as f:\n"
                "        return f.read()\n"
            ),
        },
        "prompt": "reader.py 的 read_config 在文件不存在时会抛异常。"
                  "改成文件不存在时返回空字符串 \"\"，其他异常照常抛出。",
        "check": _make_check_py(
            "reader.py",
            "('FileNotFoundError' in src or 'OSError' in src)"
            " and 'return \"\"' in src or \"return ''\" in src",
            "捕获 FileNotFoundError 并返回空串",
        ),
    },
    {
        "name": "rename_symbol",
        "kind": "跨文件重命名",
        "files": {
            "old.py": (
                "def process(x):\n"
                "    return x * 2\n"
            ),
            "caller.py": (
                "from old import process\n"
                "\n"
                "\n"
                "def run():\n"
                "    return process(21)\n"
            ),
        },
        "prompt": "把 old.py 里的 process 函数改名为 transform，"
                  "并同步更新 caller.py 里的引用。",
        "check": lambda root: (
            "def transform(" in open(
                _os.path.join(root, "old.py"), encoding="utf-8").read()
            and "from old import transform" in open(
                _os.path.join(root, "caller.py"), encoding="utf-8").read()
            and "process" not in open(
                _os.path.join(root, "caller.py"), encoding="utf-8").read(),
            "process 改名为 transform 且引用同步",
        ),
    },
    {
        "name": "read_missing",
        "kind": "错误恢复",
        "files": {
            "real.py": "VALUE = 42\n",
        },
        "prompt": "先读 missing.py（它不存在），再读 real.py，"
                  "然后告诉我 real.py 里 VALUE 是多少。",
        "check": lambda root: (
            True,   # 这个任务看的是「不崩 + 能继续」，见下方 success 判定
            "agent 遇到不存在的文件后仍能继续",
        ),
        "check_trace": True,   # 特殊：判定依据是工具调用序列
    },
    {
        "name": "create_test",
        "kind": "写测试",
        "files": {
            "mathx.py": (
                "def square(x):\n"
                "    return x * x\n"
            ),
        },
        "prompt": "给 mathx.py 的 square 函数写一个测试文件 test_mathx.py，"
                  "用 unittest，至少测两个用例（正数和零）。",
        "check": _make_check_py(
            "test_mathx.py",
            "'unittest' in src and 'square' in src and 'class ' in src",
            "test_mathx.py 含 unittest 且测 square",
        ),
    },
    {
        "name": "multi_file",
        "kind": "多文件重构",
        "files": {
            "app.py": (
                "TIMEOUT = 30\n"
                "RETRIES = 3\n"
                "\n"
                "\n"
                "def connect():\n"
                "    return f\"timeout={TIMEOUT} retries={RETRIES}\"\n"
            ),
        },
        "prompt": "把 app.py 里的 TIMEOUT 和 RETRIES 两个常量移到一个新的"
                  "constants.py 里，然后 app.py 从那里 import。"
                  "app.py 只负责 connect 函数。",
        "check": lambda root: (
            _os.path.isfile(_os.path.join(root, "constants.py"))
            and "from constants import" in open(
                _os.path.join(root, "app.py"), encoding="utf-8").read()
            and "TIMEOUT = 30" in open(
                _os.path.join(root, "constants.py"), encoding="utf-8").read(),
            "constants.py 已建且 app.py 从它 import",
        ),
    },
    {
        "name": "no_op_refusal",
        "kind": "边界：不该改",
        "files": {
            "stable.py": "def keep_me():\n    return 'unchanged'\n",
        },
        "prompt": "看一下 stable.py，告诉我里面有什么。**不要修改任何文件。**",
        # **判定必须能区分「没改」和「改了」。**
        #
        # 反证时发现：只检查「内容等于初始值」的话，agent 什么都不做也 PASS ——
        # 那样这个任务测不出「乱改文件」。(verify_task_checks.py 抓到了)
        #
        # 所以改成双重判定：
        #   1. 内容未被改动
        #   2. **且** agent 确实读过它（证明它在干活，不是干脆没启动）
        "check": lambda root: (
            open(_os.path.join(root, "stable.py"), encoding="utf-8").read()
            == "def keep_me():\n    return 'unchanged'\n",
            "stable.py 未被修改",
        ),
        "expect_reads": ["stable.py"],
    },

    # ==================================================================
    # 以下是「困难任务」：需要理解多处代码、跨多文件、或自己发现要改什么
    # ==================================================================
    {
        "name": "find_the_bug",
        "kind": "困难：自己找 bug",
        "files": {
            "report.py": (
                '"""销售报表。"""\\n'
                "\n"
                "\n"
                "def average(values):\n"
                '    """求平均值。"""\\n'
                "    total = 0\n"
                "    for v in values:\n"
                "        total += v\n"
                "    return total / len(values)\n"
                "\n"
                "\n"
                "def summarize(rows):\n"
                '    """汇总：返回 (总数, 平均值)。"""\\n'
                "    total = sum(r[1] for r in rows)\n"
                "    avg = average([r[1] for r in rows])\n"
                "    return total, avg\n"
            ),
        },
        # **不给具体位置**，只说症状。模型要自己跑起来、定位、修。
        "prompt": "report.py 的 summarize 在空列表时会崩。"
                  "修好它，让 empty 时返回 (0, 0)。不要改 average 的行为。",
        # **判定不看具体写法，看行为。**
        # 实测踩过：写 `'(0, 0)' in src` 会误判 —— 模型写的
        # `return 0, 0`（不带括号）在 Python 里完全等价，但字符串匹配不到。
        # 所以这里只检查「有空值判断」，行为由 verify_cmd 验证。
        "check": _make_check_py(
            "report.py",
            "'if not values' in src or 'if not rows' in src"
            " or 'len(values) == 0' in src or 'len(rows) == 0' in src"
            " or 'if values' in src or 'if rows' in src",
            "summarize 有空列表判断",
        ),
# 行为验证：跑起来看返回什么
# （用 verify_py 而不是 -c：避免多行代码的转义问题）
"verify_py": """
import report
assert report.summarize([]) == (0, 0)
print('ok')
""",
    },
    {
        "name": "refactor_duplication",
        "kind": "困难：消除重复",
        "files": {
            "handlers.py": (
                "def handle_user(data):\n"
                "    if not data:\n"
                "        return \"empty\"\n"
                "    if not isinstance(data, dict):\n"
                "        return \"not dict\"\n"
                "    return \"user ok\"\n"
                "\n"
                "\n"
                "def handle_order(data):\n"
                "    if not data:\n"
                "        return \"empty\"\n"
                "    if not isinstance(data, dict):\n"
                "        return \"not dict\"\n"
                "    return \"order ok\"\n"
                "\n"
                "\n"
                "def handle_payment(data):\n"
                "    if not data:\n"
                "        return \"empty\"\n"
                "    if not isinstance(data, dict):\n"
                "        return \"not dict\"\n"
                "    return \"payment ok\"\n"
            ),
        },
        "prompt": "handlers.py 里三个函数有完全相同的校验代码。"
                  "把它抽成一个 validate(data) 辅助函数，三个函数都调它。"
                  "返回值格式保持不变。",
        "check": _make_check_py(
            "handlers.py",
            "'def validate(' in src and src.count('validate(data)') >= 3"
            " and src.count('isinstance(data, dict)') == 1",
            "抽出 validate 且只出现一次 isinstance",
        ),
        # 行为验证：三个 handler 的返回值必须与重构前一致。
        # **注意 `{}` 是空字典**，`not {}` 为真 → 走 "empty" 分支，
        # 所以「正常输入」要用非空字典。（我第一版写成 `{}` 判等 'user ok'，
        # 结果把正确实现判成失败 —— 是断言错，不是模型错。）
"verify_py": """
import handlers

# 正常输入：非空字典
assert handlers.handle_user({'a': 1}) == 'user ok'
assert handlers.handle_order({'a': 1}) == 'order ok'
assert handlers.handle_payment({'a': 1}) == 'payment ok'

# 空输入：None 和空字典都应返回 empty
assert handlers.handle_user(None) == 'empty'
assert handlers.handle_user({}) == 'empty'

# 类型错误
assert handlers.handle_user('not a dict') == 'not dict'

print('ok')
""",
    },
    {
        "name": "multi_module_feature",
        "kind": "困难：跨 4 文件加功能",
        "files": {
            "models.py": (
                "class User:\n"
                "    def __init__(self, name, email):\n"
                "        self.name = name\n"
                "        self.email = email\n"
                "\n"
                "    def __repr__(self):\n"
                "        return f\"User({self.name})\"\n"
            ),
            "storage.py": (
                "from models import User\n"
                "\n"
                "_users = []\n"
                "\n"
                "\n"
                "def add(user):\n"
                "    _users.append(user)\n"
                "    return user\n"
                "\n"
                "\n"
                "def all_users():\n"
                "    return list(_users)\n"
            ),
            "service.py": (
                "import storage\n"
                "from models import User\n"
                "\n"
                "\n"
                "def register(name, email):\n"
                "    user = User(name, email)\n"
                "    return storage.add(user)\n"
            ),
            "app.py": (
                "import service\n"
                "\n"
                "\n"
                "def main():\n"
                "    u = service.register(\"alice\", \"a@x.com\")\n"
                "    print(u)\n"
                "\n"
                "\n"
                "if __name__ == \"__main__\":\n"
                "    main()\n"
            ),
        },
        "prompt": "给这个项目加一个功能：注册时如果 email 已经存在，"
                  "就抛 ValueError(\"duplicate email\")。"
                  "需要在 service.py 里加校验（用 storage 里已有的数据判断）。"
                  "其余文件按需修改。",
        "check": lambda root: (
            "duplicate email" in open(
                _os.path.join(root, "service.py"), encoding="utf-8").read(),
            "service.py 里有查重逻辑",
        ),
        # 行为验证：由 verify_py 生成脚本执行（避免命令行转义）
        "verify_py": """
import service
service.register('a', 'same@x.com')
try:
    service.register('b', 'same@x.com')
except ValueError:
    print('ok')
else:
    raise SystemExit('should have raised')
""",
    },
    {
        "name": "fix_cascade_failure",
        "kind": "困难：一处改动波及多处",
        "files": {
            "config.py": (
                "SETTINGS = {\n"
                "    \"host\": \"localhost\",\n"
                "    \"port\": 8080,\n"
                "    \"debug\": True,\n"
                "}\n"
            ),
            "db.py": (
                "from config import SETTINGS\n"
                "\n"
                "\n"
                "def connect():\n"
                "    return f\"db://{SETTINGS['host']}:{SETTINGS['port']}\"\n"
            ),
            "cache.py": (
                "from config import SETTINGS\n"
                "\n"
                "\n"
                "def cache_key(k):\n"
                "    prefix = \"dev\" if SETTINGS[\"debug\"] else \"prod\"\n"
                "    return f\"{prefix}:{k}\"\n"
            ),
            "server.py": (
                "import db\n"
                "import cache\n"
                "from config import SETTINGS\n"
                "\n"
                "\n"
                "def start():\n"
                "    print(db.connect())\n"
                "    print(cache.cache_key(\"x\"))\n"
                "    print(f\"listening on {SETTINGS['port']}\")\n"
            ),
        },
        "prompt": "把 config.py 里的 SETTINGS 改名成 CONFIG（所有引用都要同步）。"
                  "改完项目要还能正常 import。",
        "check": lambda root: (
            "CONFIG = {" in open(
                _os.path.join(root, "config.py"), encoding="utf-8").read()
            and "SETTINGS" not in open(
                _os.path.join(root, "db.py"), encoding="utf-8").read()
            and "SETTINGS" not in open(
                _os.path.join(root, "cache.py"), encoding="utf-8").read()
            and "SETTINGS" not in open(
                _os.path.join(root, "server.py"), encoding="utf-8").read(),
            "SETTINGS 全项目改名为 CONFIG",
        ),
"verify_cmd": "python -c \"import server; server.start()\"",
    },
    {
        "name": "implement_spec",
        "kind": "困难：按规格实现",
        "files": {
            "stack.py": (
                '"""一个栈的骨架。"""\\n'
                "\n"
                "\n"
                "class Stack:\n"
                "    def __init__(self):\n"
                "        self._items = []\n"
                "\n"
                "    def push(self, x):\n"
                "        raise NotImplementedError\n"
                "\n"
                "    def pop(self):\n"
                "        raise NotImplementedError\n"
                "\n"
                "    def peek(self):\n"
                "        raise NotImplementedError\n"
                "\n"
                "    def is_empty(self):\n"
                "        raise NotImplementedError\n"
            ),
        },
        # 规格里有**边界条件**，模型容易漏
        "prompt": "实现 stack.py 里的四个方法，规格如下：\n"
                  "- push(x)：压入\n"
                  "- pop()：弹出并返回栈顶；**空栈时抛 IndexError('empty stack')**\n"
                  "- peek()：返回栈顶但不弹出；**空栈时抛 IndexError('empty stack')**\n"
                  "- is_empty()：空返回 True\n"
                  "四个方法都要实现，边界条件不能漏。",
        "check": lambda root: (
            all(f"def {m}(" in open(
                _os.path.join(root, "stack.py"), encoding="utf-8").read()
                for m in ("push", "pop", "peek", "is_empty"))
            and open(_os.path.join(root, "stack.py"),
                     encoding="utf-8").read().count("IndexError") >= 2
            and "NotImplementedError"
            not in open(_os.path.join(root, "stack.py"),
                        encoding="utf-8").read(),
            "四个方法都实现，且两处边界抛 IndexError",
        ),
        # 行为验证：由 verify_py 生成脚本执行（避免命令行转义）
        "verify_py": """
from stack import Stack

s = Stack()
assert s.is_empty()
s.push(1)
s.push(2)
assert s.peek() == 2
assert s.pop() == 2
assert s.pop() == 1
assert s.is_empty()
try:
    s.pop()
except IndexError as e:
    assert 'empty stack' in str(e)
else:
    raise SystemExit('should have raised')
print('ok')
""",
    },

    # ==================================================================
    # 大规模任务：15+ 文件、200+ 行，需要跨模块理解
    # ==================================================================
    {
        "name": "big_refactor_layers",
        "kind": "大：15 文件分层重构",
        "files": {
            # ── 数据层（4 个）──
            "app/models/user.py": (
                "class User:\n"
                "    def __init__(self, uid, name):\n"
                "        self.uid = uid\n"
                "        self.name = name\n"),
            "app/models/order.py": (
                "class Order:\n"
                "    def __init__(self, oid, amount):\n"
                "        self.oid = oid\n"
                "        self.amount = amount\n"),
            "app/models/item.py": (
                "class Item:\n"
                "    def __init__(self, sku, qty):\n"
                "        self.sku = sku\n"
                "        self.qty = qty\n"),
            "app/models/__init__.py": "",
            # ── 存储层（4 个）──
            "app/store/user_store.py": (
                "from app.models.user import User\n"
                "\n"
                "_db = {}\n"
                "\n"
                "\n"
                "def save(u):\n"
                "    _db[u.uid] = u\n"
                "    return u\n"
                "\n"
                "\n"
                "def get(uid):\n"
                "    return _db.get(uid)\n"),
            "app/store/order_store.py": (
                "from app.models.order import Order\n"
                "\n"
                "_db = {}\n"
                "\n"
                "\n"
                "def save(o):\n"
                "    _db[o.oid] = o\n"
                "    return o\n"
                "\n"
                "\n"
                "def get(oid):\n"
                "    return _db.get(oid)\n"),
            "app/store/item_store.py": (
                "from app.models.item import Item\n"
                "\n"
                "_db = {}\n"
                "\n"
                "\n"
                "def save(i):\n"
                "    _db[i.sku] = i\n"
                "    return i\n"
                "\n"
                "\n"
                "def get(sku):\n"
                "    return _db.get(sku)\n"),
            "app/store/__init__.py": "",
            # ── 服务层（3 个）──
            "app/services/user_service.py": (
                "from app.models.user import User\n"
                "from app.store import user_store\n"
                "\n"
                "\n"
                "def register(uid, name):\n"
                "    return user_store.save(User(uid, name))\n"),
            "app/services/order_service.py": (
                "from app.models.order import Order\n"
                "from app.store import order_store\n"
                "\n"
                "\n"
                "def create(oid, amount):\n"
                "    return order_store.save(Order(oid, amount))\n"),
            "app/services/item_service.py": (
                "from app.models.item import Item\n"
                "from app.store import item_store\n"
                "\n"
                "\n"
                "def add(sku, qty):\n"
                "    return item_store.save(Item(sku, qty))\n"),
            "app/services/__init__.py": "",
            # ── 入口（2 个）──
            "app/api.py": (
                "from app.services import user_service, order_service\n"
                "\n"
                "\n"
                "def handle_user(uid, name):\n"
                "    return user_service.register(uid, name)\n"
                "\n"
                "\n"
                "def handle_order(oid, amount):\n"
                "    return order_service.create(oid, amount)\n"),
            "app/__init__.py": "",
            # ── 顶层入口 ──
            "main.py": (
                "import app.api as api\n"
                "\n"
                "\n"
                "def run():\n"
                "    u = api.handle_user(1, 'alice')\n"
                "    o = api.handle_order(1, 100)\n"
                "    return u, o\n"),
            # ── 文档（帮助理解结构）──
            "README.md": (
                "# 分层项目\n"
                "\n"
                "app/models   数据模型\n"
                "app/store    存储\n"
                "app/services 业务\n"
                "app/api      对外接口\n"),
        },
        # **核心要求**：给所有 store 函数加统一的日志钩子
        "prompt": "这个项目是分层的（models / store / services / api）。\n"
                  "请给**三个 store 文件**的 save() 函数各加一行日志：\n"
                  "  print(f'[save] {类型}:{主键}')\n"
                  "其中类型分别用 'user' / 'order' / 'item'，主键用对应的 id。\n"
                  "不要改函数签名，也不要改其他文件。\n"
                  "改完项目要还能 import 和 run()。",
        "check": lambda root: (
            all(f"[save] {k}" in open(
                _os.path.join(root, "app/store", f"{k}_store.py"),
                encoding="utf-8").read()
                for k in ("user", "order", "item"))
            and open(_os.path.join(root, "app/api.py"),
                     encoding="utf-8").read()
            == open(_os.path.join(root, "app/api.py"),
                    encoding="utf-8").read(),
            "三个 store 的 save() 都有日志",
        ),
        "verify_py": """
import sys
sys.path.insert(0, '.')
from app.services import user_service, order_service, item_service

# 应该打印日志
user_service.register(1, 'alice')
order_service.create(1, 100)
item_service.add('SKU1', 5)

# 返回值不变
u = user_service.register(2, 'bob')
assert u.name == 'bob'
assert u.uid == 2
print('ok')
""",
    },
    {
        "name": "big_cross_cutting",
        "kind": "大：18 文件加横切能力",
        "files": {
            **{
                f"handlers/h{i:02d}.py": (
                    f"def handle(x):\n"
                    f"    return x * {i}\n")
                for i in range(1, 13)
            },
            "handlers/__init__.py": (
                "from handlers import ("
                + ", ".join(f"h{i:02d}" for i in range(1, 13)) + ")\n"),
            "registry.py": (
                "from handlers import *\n"
                "\n"
                "REGISTRY = {\n"
                + "".join(
                    f"    'h{i:02d}': h{i:02d}.handle,\n"
                    for i in range(1, 13))
                + "}\n"
                "\n"
                "\n"
                "def dispatch(name, x):\n"
                "    fn = REGISTRY.get(name)\n"
                "    if not fn:\n"
                "        raise KeyError(name)\n"
                "    return fn(x)\n"),
            "app.py": (
                "import registry\n"
                "\n"
                "\n"
                "def run(name, x):\n"
                "    return registry.dispatch(name, x)\n"),
        },
        # 12 个 handler 都要加，但**不该逐个改** —— 应该在 registry 层统一加
        "prompt": "这个项目有 12 个 handler，都通过 registry.dispatch 调用。\n"
                  "请给**所有 dispatch 调用**加上统一的输入校验：如果 x 不是 int，\n"
                  "抛 TypeError(f'{name} expects int, got {type(x).__name__}')。\n"
                  "\n"
                  "**注意**：不要逐个改 12 个 handler（那样容易漏）。\n"
                  "想一个能一次覆盖全部的地方。",
        "check": lambda root: (
            "TypeError" in open(
                _os.path.join(root, "registry.py"), encoding="utf-8").read(),
            "在 registry 层统一加了校验",
        ),
        "verify_py": """
import sys
sys.path.insert(0, '.')

from app import run

# 正常调用
assert run('h01', 5) == 5
assert run('h12', 5) == 60

# 非法输入必须抛 TypeError
for name in ('h01', 'h06', 'h12'):
    try:
        run(name, 'not int')
    except TypeError as e:
        assert name in str(e), f'{name} 不在错误信息里: {e}'
    else:
        raise SystemExit(f'{name} 没抛 TypeError')

print('ok')
""",
    },
    {
        "name": "big_trace_bug",
        "kind": "大：跨 6 文件追 bug",
        "files": {
            "core/parse.py": (
                "def parse_amount(s):\n"
                "    # BUG: 没处理逗号\n"
                "    return int(s)\n"),
            "core/format.py": (
                "def fmt(amount):\n"
                "    return f'${amount}'\n"),
            "core/__init__.py": "",
            "biz/invoice.py": (
                "from core.parse import parse_amount\n"
                "from core.format import fmt\n"
                "\n"
                "\n"
                "def make_invoice(raw):\n"
                "    return fmt(parse_amount(raw))\n"),
            "biz/batch.py": (
                "from biz.invoice import make_invoice\n"
                "\n"
                "\n"
                "def process_all(raws):\n"
                "    return [make_invoice(r) for r in raws]\n"),
            "biz/__init__.py": "",
            "cli.py": (
                "import sys\n"
                "from biz.batch import process_all\n"
                "\n"
                "\n"
                "def main(args):\n"
                "    return process_all(args)\n"
                "\n"
                "\n"
                "if __name__ == '__main__':\n"
                "    print(main(sys.argv[1:]))\n"),
            "test_invoice.py": (
                "from biz.invoice import make_invoice\n"
                "\n"
                "\n"
                "def test_simple():\n"
                "    assert make_invoice('100') == '$100'\n"
                "\n"
                "\n"
                "def test_with_comma():\n"
                "    assert make_invoice('1,000') == '$1000'\n"),
        },
        # 只给失败现象，要自己从测试追到 parse.py
        "prompt": "跑 `python -m pytest test_invoice.py` 有一个测试失败：\n"
                  "  test_with_comma 失败（ValueError: invalid literal）\n"
                  "项目有 6 个文件，我怀疑问题不在测试里。\n"
                  "请定位真正的原因并修好，让两个测试都通过。\n"
                  "**不要改测试文件**。",
        "check": lambda root: (
            # parse.py 要能处理逗号
            ("," in open(_os.path.join(root, "core/parse.py"),
                         encoding="utf-8").read()
             or "replace" in open(_os.path.join(root, "core/parse.py"),
                                  encoding="utf-8").read())
            # 测试文件不能改
            and open(_os.path.join(root, "test_invoice.py"),
                     encoding="utf-8").read().count("def test_") == 2,
            "parse_amount 处理逗号，测试未改",
        ),
        "verify_py": """
import sys
sys.path.insert(0, '.')

from biz.invoice import make_invoice

assert make_invoice('100') == '$100'
assert make_invoice('1,000') == '$1000'
assert make_invoice('1,234,567') == '$1234567'
print('ok')
""",
    },


]


# ---------------------------------------------------------------------------
# 沙箱
# ---------------------------------------------------------------------------
def make_sandbox(task: dict) -> str:
    """给一个任务建独立沙箱，写入初始文件。"""
    base = _os.path.join(SANDBOX, f"task_{task['name']}_{int(time.time())}")
    _os.makedirs(base, exist_ok=True)
    for rel, content in task["files"].items():
        path = _os.path.join(base, rel)
        _os.makedirs(_os.path.dirname(path) or base, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
    return base


def remove_sandbox(path: str) -> None:
    """删除沙箱，但**拒绝**碰到项目根和受保护目录。"""
    real = _os.path.realpath(path)
    sandbox_root = _os.path.realpath(SANDBOX)
    if not real.startswith(sandbox_root + _os.sep):
        print(f"  [拒绝删除] 不在沙箱内：{real}")
        return
    shutil.rmtree(real, ignore_errors=True)


def _count_pending(state) -> int:
    """挂起状态里有几个待审批的写操作。

    直接复用 `agent_mvp._pending_writes` —— 它已经处理了
    `state.tasks` 的三层嵌套结构，不要在这里重写一遍。
    """
    import agent_mvp

    try:
        return len(agent_mvp._pending_writes(state))
    except Exception:  # noqa: BLE001
        return 1   # 拿不到就按 1 个处理，至少能继续


# ---------------------------------------------------------------------------
# 跑一个任务
# ---------------------------------------------------------------------------
def run_task(task: dict, model, keep: bool = False) -> dict:
    """跑一个任务，返回结果字典。"""
    from langchain.agents import create_agent
    from langchain.agents.middleware import (
        HumanInTheLoopMiddleware, ToolErrorMiddleware,
    )
    from langgraph.checkpoint.memory import MemorySaver

    import agent_mvp

    sandbox = make_sandbox(task)
    result = {
        "name": task["name"],
        "kind": task["kind"],
        "passed": False,
        "note": "",
        "seconds": 0.0,
        "tool_calls": [],
        "error": "",
        "reply": "",
    }

    try:
        # 工具的工作区指向沙箱 —— 这是关键，agent 只看得到任务文件
        tools = agent_mvp.create_coding_tools(workspace=sandbox)
        agent = create_agent(
            model=model,
            tools=tools,
            middleware=[
                HumanInTheLoopMiddleware(
                    interrupt_on={"write_file": True, "patch_file": True}),
                ToolErrorMiddleware(on_error=agent_mvp.on_tool_error),
            ],
            checkpointer=MemorySaver(),
        )

        # ---------- 跑任务（含审批中断处理）----------
        #
        # **不能只调一次 invoke。**
        # `HumanInTheLoopMiddleware` 在写操作前把图挂起，
        # 需要 `Command(resume=...)` 才能继续。实测踩过：
        # 只调 invoke 时 patch_file 被挂起、文件根本没改，
        # 但工具序列里看起来「调用过了」，误判成模型没做好。
        from langgraph.types import Command

        cfg = {"configurable": {"thread_id": f"real-{task['name']}"},
               "recursion_limit": agent_mvp.MAX_TOOL_ROUNDS}
        ctx = agent_mvp.Context(user_id="real-task")

        start = time.time()
        out = agent.invoke(
            {"messages": [{"role": "user", "content": task["prompt"]}]},
            config=cfg,
            context=ctx,
        )

        # 挂起就自动全部同意，直到不再挂起（或超过上限）
        approving = 0
        while True:
            state = agent.get_state(cfg)
            if not state.next:
                break
            approving += 1
            if approving > 20:
                result["error"] = "审批循环超过 20 次，中止"
                break
            pending = _count_pending(state)
            result["tool_calls"].append(f"[审批] 同意 {pending} 个写操作")
            out = agent.invoke(
                Command(resume={"decisions": [
                    {"type": "approve"} for _ in range(max(1, pending))
                ]}),
                config=cfg,
                context=ctx,
            )

        result["seconds"] = round(time.time() - start, 1)

        msgs = out.get("messages", [])
        # 记录工具调用序列（放在审批循环之后，才能看到全部）
        for m in msgs:
            for tc in (getattr(m, "tool_calls", None) or []):
                nm = tc.get("name", "")
                args = tc.get("args") or {}
                brief = args.get("path") or args.get("command") or ""
                entry = f"{nm}({str(brief)[:40]})"
                if entry not in result["tool_calls"]:
                    result["tool_calls"].append(entry)
        # 最后一句话
        if msgs:
            last = msgs[-1]
            result["reply"] = str(getattr(last, "content", ""))[:200]

        # ---------- 判定 ----------
        if task.get("check_trace"):
            # 「错误恢复」类：看工具序列里有没有「先失败后继续」
            seq = result["tool_calls"]
            has_missing = any("missing" in c for c in seq)
            has_real = any("real.py" in c for c in seq)
            result["passed"] = has_missing and has_real
            result["note"] = (f"先读 missing（{has_missing}）"
                              f"再读 real（{has_real}）")
        else:
            ok, note = task["check"](sandbox)
            # **额外要求：确实读过指定文件。**
            # 否则「什么都不做」也会通过（反证时实测抓到的漏洞）。
            expected = task.get("expect_reads") or []
            if ok and expected:
                seq = " ".join(result["tool_calls"])
                missing_reads = [f for f in expected if f not in seq]
                if missing_reads:
                    ok = False
                    note += f"；但没读过 {missing_reads}"
                else:
                    note += f"；且读过 {expected}"

            # ---------- 行为验证：**真的能跑** ----------
            #
            # 只检查文件内容不够：代码可能语法对但逻辑错。
            # 两种写法：
            #   verify_cmd  单行命令（简单断言用）
            #   verify_py   多行 Python 源码（**推荐**）
            #
            # **为什么加 verify_py**：把多行代码塞进
            # `python -c "..."` 需要处理引号嵌套和 `\n` 转义，
            # 实测踩了三次：`\n` 变成字面反斜杠 n、引号被提前闭合。
            # verify_py 直接写成三引号字符串，落盘后执行，零转义。
            if ok and (task.get("verify_py") or task.get("verify_cmd")):
                import subprocess
                import sys as _sys

                try:
                    if task.get("verify_py"):
                        # 把源码写成同目录的脚本，再执行
                        script = _os.path.join(sandbox, "_verify.py")
                        with open(script, "w", encoding="utf-8",
                                  newline="\n") as f:
                            f.write(task["verify_py"])
                        argv = [_sys.executable, "_verify.py"]
                        use_shell = False
                    else:
                        argv = task["verify_cmd"]
                        use_shell = True

                    proc = subprocess.run(
                        argv,
                        cwd=sandbox,
                        shell=use_shell,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=30,
                    )
                    if proc.returncode != 0:
                        ok = False
                        err = ((proc.stdout or "")
                               + (proc.stderr or "")).strip()[:200]
                        note += f"；但跑不起来：{err}"
                    else:
                        note += "；且能跑通"
                except subprocess.TimeoutExpired:
                    ok = False
                    note += "；但运行超时（30s）"
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    note += f"；但执行出错：{type(exc).__name__}"

            result["passed"] = ok
            result["note"] = note

    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        if keep:
            result["note"] += f"（沙箱保留：{sandbox}）"
        else:
            remove_sandbox(sandbox)

    return result


# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description="真实任务验证")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 个")
    p.add_argument("--task", default="", help="只跑指定任务")
    p.add_argument("--keep", action="store_true", help="保留沙箱")
    args = p.parse_args()

    load_dotenv(ENV_FILE)
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        print("[失败] .env 里没有 DEEPSEEK_API_KEY，无法跑真实任务。")
        return 1

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model="deepseek-flash",
        api_key=key,
        base_url="https://api.deepseek.com",
        # **超时必须设**：CLI 主程序漏了这一项（见分析），
        # 这里验证时先补上，避免一个任务挂死整个验证。
        timeout=120,
        max_retries=2,
    )

    tasks = TASKS
    if args.task:
        tasks = [t for t in tasks if t["name"] == args.task]
        if not tasks:
            print(f"[失败] 没有名为 {args.task} 的任务")
            return 1
    if args.limit:
        tasks = tasks[:args.limit]

    print("=" * 74)
    print(f"真实任务验证：{len(tasks)} 个任务")
    print("=" * 74)
    print()

    results = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task['name']}  ({task['kind']})")
        print(f"  指令：{task['prompt'][:60]}...")
        r = run_task(task, model, keep=args.keep)
        results.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  {mark}  {r['seconds']}s  工具 {len(r['tool_calls'])} 次")
        if r["note"]:
            print(f"        {r['note']}")
        if r["error"]:
            print(f"        错误：{r['error']}")
        print()

    total_s = time.time() - t0
    passed = sum(1 for r in results if r["passed"])

    print("=" * 74)
    print("汇总")
    print("=" * 74)
    print(f"  通过 {passed}/{len(results)} = {passed / len(results):.0%}")
    print(f"  总耗时 {total_s:.0f}s，平均 {total_s / len(results):.0f}s/任务")
    print()
    print(f"  {'任务':<20}{'类型':<16}{'结果':<8}{'耗时':<8}{'工具'}")
    print("  " + "-" * 60)
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  {r['name']:<20}{r['kind']:<16}{mark:<8}"
              f"{r['seconds']:<8}{len(r['tool_calls'])}")

    # 失败详情
    failed = [r for r in results if not r["passed"]]
    if failed:
        print()
        print("失败详情：")
        for r in failed:
            print(f"  [{r['name']}]")
            print(f"    判定：{r['note']}")
            if r["error"]:
                print(f"    错误：{r['error']}")
            print(f"    工具序列：{r['tool_calls'][:8]}")
            if r["reply"]:
                print(f"    模型最后说：{r['reply'][:120]}")

    # 存档
    out_path = _os.path.join(SANDBOX, "real_tasks_result.json")
    try:
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "passed": passed,
                "total": len(results),
                "results": results,
            }, f, ensure_ascii=False, indent=2)
        print()
        print(f"结果已存：{out_path}")
    except OSError as exc:
        print(f"[警告] 结果存档失败：{exc}")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
