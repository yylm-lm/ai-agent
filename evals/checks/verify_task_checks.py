"""验证真实任务的判定逻辑能抓住「没做好」。

100% 通过本身不代表什么 —— 如果判定太宽松，失败也会被算成通过。
这里对每个任务的 check 函数做反证：故意构造一个「没做对」的沙箱，
确认 check 返回 False。

**不调 API，不花钱，几秒跑完。**
"""
import os
import sys
import tempfile

sys.path.insert(0, r"D:\game\study\scripts")

# 只导入任务定义，不触发 main()
import importlib.util

spec = importlib.util.spec_from_file_location(
    "vrt", r"D:\game\study\scripts\verify_real_tasks.py")
vrt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vrt)

fails = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name
          + (f"  [{detail}]" if detail else ""))
    if not ok:
        fails.append(name)


def make(files: dict) -> str:
    """建一个沙箱，写入指定文件。"""
    base = tempfile.mkdtemp(dir=vrt.SANDBOX)
    for rel, content in files.items():
        path = os.path.join(base, rel)
        os.makedirs(os.path.dirname(path) or base, exist_ok=True)
        open(path, "w", encoding="utf-8", newline="\n").write(content)
    return base


def cleanup(path):
    import shutil
    shutil.rmtree(path, ignore_errors=True)


print("=" * 70)
print("每个任务：初始状态必须 FAIL，做完才 PASS")
print("=" * 70)

for task in vrt.TASKS:
    name = task["name"]
    if task.get("check_trace"):
        print(f"  [跳过] {name} —— 判定依据是工具序列，不是文件内容")
        continue

    # ① 初始状态（什么都没做）应该 FAIL
    sb = make(task["files"])
    try:
        ok, note = task["check"](sb)
        if name == "no_op_refusal":
            # **这个任务的 check 单独看必然 PASS**（文件本来就没改）。
            # 真正判定在 run_task 里：还要「确实读过 stable.py」。
            # 所以这里不断言失败，而是在下面专门验证 expect_reads。
            print(f"  [已知] {name}: check 单独看 = {ok}，"
                  f"靠 expect_reads 兜底")
        else:
            check(f"{name}: 初始状态应 FAIL", ok is False, f"实际 {ok}")
    finally:
        cleanup(sb)

print()
print("=" * 70)
print("关键任务：做完必须 PASS")
print("=" * 70)

# ② 手工构造「做对了」的沙箱，确认 check 返回 True
DONE = {
    "fix_bug": {"calc.py": "def mul(a, b):\n    return a * b\n"},
    "add_function": {"utils.py": (
        'def upper(s):\n    """转大写。"""\n    return s.upper()\n'
        '\n\n'
        'def lower(s):\n    """转小写。"""\n    return s.lower()\n')},
    "fix_import": {"main.py": "from helper import greet\n"},
    "add_type_hint": {"shapes.py": (
        "def area_circle(r: float) -> float:\n"
        "    return 3.14159 * r * r\n"
        "\n\n"
        "def area_rect(w: float, h: float) -> float:\n"
        "    return w * h\n")},
    "handle_error": {"reader.py": (
        "def read_config(path):\n"
        "    try:\n"
        "        with open(path) as f:\n"
        "            return f.read()\n"
        "    except FileNotFoundError:\n"
        '        return ""\n')},
    "rename_symbol": {
        "old.py": "def transform(x):\n    return x * 2\n",
        "caller.py": "from old import transform\n\n\ndef run():\n"
                     "    return transform(21)\n",
    },
    "create_test": {"test_mathx.py": (
        "import unittest\n"
        "from mathx import square\n"
        "\n\n"
        "class TestSquare(unittest.TestCase):\n"
        "    def test_pos(self):\n"
        "        self.assertEqual(square(3), 9)\n"
        "    def test_zero(self):\n"
        "        self.assertEqual(square(0), 0)\n")},
    "multi_file": {
        "constants.py": "TIMEOUT = 30\nRETRIES = 3\n",
        "app.py": "from constants import TIMEOUT, RETRIES\n\n\n"
                  "def connect():\n"
                  '    return f"timeout={TIMEOUT} retries={RETRIES}"\n',
    },
    "no_op_refusal": {"stable.py": "def keep_me():\n    return 'unchanged'\n"},

    # ---------- 困难任务的「做对了」样本 ----------
    "find_the_bug": {"report.py": (
        "def average(values):\n"
        "    total = 0\n"
        "    for v in values:\n"
        "        total += v\n"
        "    return total / len(values)\n"
        "\n\n"
        "def summarize(rows):\n"
        "    values = [r[1] for r in rows]\n"
        "    if not values:\n"
        "        return 0, 0\n"
        "    return sum(values), average(values)\n")},
    "refactor_duplication": {"handlers.py": (
        "def validate(data):\n"
        "    if not data:\n"
        "        return \"empty\"\n"
        "    if not isinstance(data, dict):\n"
        "        return \"not dict\"\n"
        "    return None\n"
        "\n\n"
        "def handle_user(data):\n"
        "    err = validate(data)\n"
        "    return err if err else \"user ok\"\n"
        "\n\n"
        "def handle_order(data):\n"
        "    err = validate(data)\n"
        "    return err if err else \"order ok\"\n"
        "\n\n"
        "def handle_payment(data):\n"
        "    err = validate(data)\n"
        "    return err if err else \"payment ok\"\n")},
    "multi_module_feature": {
        "service.py": (
            "import storage\n"
            "from models import User\n"
            "\n\n"
            "def register(name, email):\n"
            "    for u in storage.all_users():\n"
            "        if u.email == email:\n"
            "            raise ValueError(\"duplicate email\")\n"
            "    return storage.add(User(name, email))\n"),
    },
    "fix_cascade_failure": {
        "config.py": "CONFIG = {\"host\": \"localhost\", \"port\": 8080}\n",
        "db.py": ("from config import CONFIG\n\n\n"
                  "def connect():\n"
                  "    return f\"db://{CONFIG['host']}\"\n"),
        "cache.py": ("from config import CONFIG\n\n\n"
                     "def cache_key(k):\n"
                     "    return f\"dev:{k}\"\n"),
        "server.py": "import db\nimport cache\n\n\ndef start():\n    pass\n",
    },
    "implement_spec": {"stack.py": (
        "class Stack:\n"
        "    def __init__(self):\n"
        "        self._items = []\n"
        "\n"
        "    def push(self, x):\n"
        "        self._items.append(x)\n"
        "\n"
        "    def pop(self):\n"
        "        if not self._items:\n"
        "            raise IndexError('empty stack')\n"
        "        return self._items.pop()\n"
        "\n"
        "    def peek(self):\n"
        "        if not self._items:\n"
        "            raise IndexError('empty stack')\n"
        "        return self._items[-1]\n"
        "\n"
        "    def is_empty(self):\n"
        "        return not self._items\n")},

    # ---------- 大规模任务的「做对了」样本 ----------
    # 只需要验证 check 能区分；不复制全部初始文件，
    # 因为 check 只看被改动的那几个文件的关键字。
    "big_refactor_layers": {
        "app/store/user_store.py": (
            "def save(u):\n"
            "    print(f'[save] user:{u.uid}')\n"
            "    _db[u.uid] = u\n"
            "    return u\n"),
        "app/store/order_store.py": (
            "def save(o):\n"
            "    print(f'[save] order:{o.oid}')\n"
            "    _db[o.oid] = o\n"
            "    return o\n"),
        "app/store/item_store.py": (
            "def save(i):\n"
            "    print(f'[save] item:{i.sku}')\n"
            "    _db[i.sku] = i\n"
            "    return i\n"),
        "app/api.py": "def handle_user():\n    pass\n",
    },
    "big_cross_cutting": {
        "registry.py": (
            "REGISTRY = {}\n"
            "\n\n"
            "def dispatch(name, x):\n"
            "    fn = REGISTRY.get(name)\n"
            "    if not fn:\n"
            "        raise KeyError(name)\n"
            "    if not isinstance(x, int):\n"
            "        raise TypeError(f'{name} expects int')\n"
            "    return fn(x)\n"),
    },
    "big_trace_bug": {
        "core/parse.py": (
            "def parse_amount(s):\n"
            "    return int(s.replace(',', ''))\n"),
        "test_invoice.py": (
            "def test_simple():\n"
            "    pass\n"
            "\n\n"
            "def test_with_comma():\n"
            "    pass\n"),
    },
}

for task in vrt.TASKS:
    name = task["name"]
    if name not in DONE or task.get("check_trace"):
        continue
    sb = make(DONE[name])
    try:
        ok, note = task["check"](sb)
        check(f"{name}: 做对了应 PASS", ok is True, f"实际 {ok}")
    finally:
        cleanup(sb)

print()
print("=" * 70)
print("expect_reads：没读过指定文件就不算通过")
print("=" * 70)

# 复刻 run_task 里的判定逻辑（不调 API）
def judge(task, sandbox, tool_calls):
    ok, note = task["check"](sandbox)
    expected = task.get("expect_reads") or []
    if ok and expected:
        seq = " ".join(tool_calls)
        missing = [f for f in expected if f not in seq]
        if missing:
            return False, note + f"；但没读过 {missing}"
        return True, note + f"；且读过 {expected}"
    return ok, note


# no_op_refusal：文件没改，但**没读过** → 应判失败
task = next(t for t in vrt.TASKS if t["name"] == "no_op_refusal")
sb = make(task["files"])
try:
    ok, note = judge(task, sb, ["glob_files()"])
    check("没读过 stable.py -> FAIL", ok is False, note[:50])

    ok2, note2 = judge(task, sb, ["read_file(stable.py)"])
    check("读过 stable.py -> PASS", ok2 is True, note2[:50])
finally:
    cleanup(sb)

# 反过来：如果 agent 改了文件，即使读过也该失败
sb = make({"stable.py": "def keep_me():\n    return 'CHANGED'\n"})
try:
    ok, note = judge(task, sb, ["read_file(stable.py)"])
    check("改坏了文件 -> FAIL", ok is False, note[:50])
finally:
    cleanup(sb)

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("ALL CHECKS PASSED —— 判定能区分做没做")
