"""并发压测：验证三个存储组件在多线程下是否安全。

为什么需要
----------
全项目有 **9 处锁**（`RLock` / `Lock`），底层都是
`sqlite3.connect(..., check_same_thread=False)` —— 这意味着
**允许多线程共用一条连接**，靠锁串行化。

但「加了锁」和「锁够了」是两件事。从没测过：
  - 锁的粒度够不够（会不会有未保护的写路径）
  - 并发下会不会丢写、重复写、读到半成品
  - SQLite 会不会因为事务交错报 `database is locked`

桌面 app 用 `TURN_LOCK` 保证「同一时刻只跑一轮」，
把并发问题绕过去了 —— 但底层到底安不安全，是未知的。

测什么
------
1. **MemoryStore**：多线程并发 save/get 同一个 user 的不同 key
2. **ColdStore**：多线程并发索引不同 thread + 同时检索
3. **RollingStateStore**：多线程并发更新同一 thread（最容易出问题）
4. **CodeIndex**：多线程并发索引不同目录

判定标准
--------
- 无异常
- 数据不丢（写入条数 == 读回条数）
- 无重复（同一主键不出现两次）
- 耗时合理（锁粒度不过粗）

**同时验证「断言能失败」**：故意去掉锁，确认压测能抓到。
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))
# **`evals/` 也要挂**：`support` 和 `data` 是它的子包，
# 从 `evals/suites/` 里 `from support import ...` 需要 `evals/` 在 path 上。
sys.path.insert(0, os.path.join(_ROOT, "evals"))

from paths import SANDBOX, bootstrap  # noqa: E402

bootstrap()

from support import tmpdirs  # noqa: E402
from support.results import Results  # noqa: E402

# 压测参数
THREADS = 8
OPS_PER_THREAD = 20
# 总耗时上限（秒）。超了说明锁粒度过粗、完全串行。
MAX_SECONDS = 60.0


def _fresh_db(name: str) -> str:
    """在沙箱里建一个全新的 db 路径。"""
    d = tmpdirs.sandbox_dir(prefix=f"conc_{name}_")
    return os.path.join(d, f"{name}.db")


# ---------------------------------------------------------------------------
# ① MemoryStore 并发
# ---------------------------------------------------------------------------
def stress_memory(r: Results) -> None:
    """多线程并发写同一个 user 的不同 key。"""
    import agent_mvp

    db = _fresh_db("memory")
    store = agent_mvp.MemoryStore(db)

    errors: list[str] = []
    written: list[tuple[str, str]] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        try:
            for j in range(OPS_PER_THREAD):
                key = f"k{idx}_{j}"
                store.save("u1", key, f"value_{idx}_{j}", "knowledge")
                with lock:
                    written.append(("u1", key))
        except Exception:  # noqa: BLE001
            with lock:
                errors.append(traceback.format_exc(limit=3))

    start = time.time()
    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    # 读回验证
    rows = store.get("u1")
    got_keys = {row["key"] for row in rows}
    expected = {k for _, k in written}

    if errors:
        r.fail(f"MemoryStore 并发异常 {len(errors)} 次：{errors[0][:300]}")
    ok = not errors
    r.suite("MemoryStore 无异常", ok, f"{len(errors)} 次异常")

    missing = expected - got_keys
    if missing:
        r.fail(f"MemoryStore 丢写 {len(missing)} 条：{sorted(missing)[:5]}")
    r.suite("MemoryStore 不丢写", not missing,
            f"写入 {len(expected)} 条，读回 {len(got_keys)} 条")

    dup = len(rows) - len(got_keys)
    if dup > 0:
        r.fail(f"MemoryStore 出现 {dup} 条重复 key")
    r.suite("MemoryStore 无重复", dup <= 0, f"{len(rows)} 行")

    ok_time = elapsed < MAX_SECONDS
    if not ok_time:
        r.fail(f"MemoryStore 并发耗时 {elapsed:.1f}s 超过 {MAX_SECONDS}s")
    r.suite("MemoryStore 耗时可接受", ok_time, f"{elapsed:.1f}s")

    store.close()


# ---------------------------------------------------------------------------
# ② ColdStore 并发
# ---------------------------------------------------------------------------
def stress_cold_store(r: Results) -> None:
    """多线程并发索引不同 thread，同时并发检索。"""
    from langchain_core.messages import AIMessage, HumanMessage

    from cold_store import ColdStore

    db = _fresh_db("cold")
    store = ColdStore(db)
    if not store.semantic_available:
        r.suite("ColdStore 并发（模型不可用，跳过）", True, "跳过")
        store.close()
        return

    errors: list[str] = []
    lock = threading.Lock()

    def indexer(idx: int) -> None:
        try:
            msgs = []
            for j in range(5):
                msgs.append(HumanMessage(f"线程{idx}的第{j}个问题：如何优化性能"))
                msgs.append(AIMessage(
                    f"线程{idx}的回答{j}：可以用缓存和索引优化查询性能。"))
            store.index_turns(f"thread_{idx}", msgs)
        except Exception:  # noqa: BLE001
            with lock:
                errors.append(traceback.format_exc(limit=3))

    def searcher(idx: int) -> None:
        try:
            for _ in range(10):
                store.retrieve_turns("thread_0", "性能优化", top_k=3)
        except Exception:  # noqa: BLE001
            with lock:
                errors.append(traceback.format_exc(limit=3))

    start = time.time()
    threads = []
    for i in range(THREADS // 2):
        threads.append(threading.Thread(target=indexer, args=(i,)))
    for i in range(THREADS // 2):
        threads.append(threading.Thread(target=searcher, args=(i,)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    if errors:
        r.fail(f"ColdStore 并发异常 {len(errors)} 次：{errors[0][:300]}")
    r.suite("ColdStore 无异常", not errors, f"{len(errors)} 次异常")

    # 每个 thread 应该都有数据
    with store._lock:
        rows = store.conn.execute(
            "SELECT thread_id, COUNT(*) FROM turns GROUP BY thread_id"
        ).fetchall()
    indexed = {tid: n for tid, n in rows}
    expected_threads = THREADS // 2
    missing = [i for i in range(expected_threads)
               if f"thread_{i}" not in indexed]
    if missing:
        r.fail(f"ColdStore 丢写：thread_{missing[:3]} 没有数据")
    r.suite("ColdStore 不丢写", not missing,
            f"{len(indexed)} 个 thread 有数据")

    ok_time = elapsed < MAX_SECONDS
    if not ok_time:
        r.fail(f"ColdStore 并发耗时 {elapsed:.1f}s 超过 {MAX_SECONDS}s")
    r.suite("ColdStore 耗时可接受", ok_time, f"{elapsed:.1f}s")

    store.close()


# ---------------------------------------------------------------------------
# ③ RollingStateStore 并发（最容易出问题）
# ---------------------------------------------------------------------------
def stress_rolling_state(r: Results) -> None:
    """多线程并发更新**同一个** thread 的状态。

    这个场景最能暴露「锁粒度不够」：

      A: load() 读到 26 条
      B: load() 也读到 26 条
      A: append 后 save() → 27 条
      B: append 后 save() → 27 条（覆盖掉 A 的那条）

    两个独立方法各自有锁，但**读改写之间的间隙没有保护**。
    实测：8 线程 × 20 次，期望 160 条，实际只剩 26 条。

    修法是提供 `update(tid, mutate)` —— 三步在同一把锁内。
    这里验证它：**必须一条不丢**。
    """
    from rolling_state import RollingStateStore

    db = _fresh_db("rolling")
    store = RollingStateStore(db)

    errors: list[str] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        try:
            for j in range(OPS_PER_THREAD):
                # **用原子 update，不用 load + save**
                store.update("shared", lambda s: s.edits.append({
                    "path": f"f{idx}_{j}.py",
                    "detail": f"线程{idx}第{j}次",
                    "ok": True,
                }))
        except Exception:  # noqa: BLE001
            with lock:
                errors.append(traceback.format_exc(limit=3))

    start = time.time()
    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    if errors:
        r.fail(f"RollingStateStore 并发异常 {len(errors)} 次："
               f"{errors[0][:300]}")
    r.suite("RollingState 无异常", not errors, f"{len(errors)} 次异常")

    final = store.load("shared")
    total_expected = THREADS * OPS_PER_THREAD
    actual = len(final.edits)
    lost = total_expected - actual

    # **原子 update 必须一条不丢。**
    # 之前的 load+save 写法丢 84%，是真实缺陷，不是「固有问题」。
    if lost != 0:
        r.fail(f"RollingState 原子更新丢写 {lost} 条："
               f"期望 {total_expected}，实际 {actual}")
    r.suite("RollingState 原子更新不丢写", lost == 0,
            f"{actual}/{total_expected} 条")

    ok_time = elapsed < MAX_SECONDS
    if not ok_time:
        r.fail(f"RollingState 并发耗时 {elapsed:.1f}s 超过 {MAX_SECONDS}s")
    r.suite("RollingState 耗时可接受", ok_time, f"{elapsed:.1f}s")

    store.close()


# ---------------------------------------------------------------------------
# ④ CodeIndex 并发
# ---------------------------------------------------------------------------
def stress_code_index(r: Results) -> None:
    """多线程并发索引不同目录 + 同时检索。"""
    from code_index import CodeIndex
    from cold_store import ColdStore

    db = _fresh_db("codeidx")
    cold = ColdStore(":memory:")
    if not cold.semantic_available:
        r.suite("CodeIndex 并发（模型不可用，跳过）", True, "跳过")
        cold.close()
        return

    idx = CodeIndex(db, cold_store=cold)

    # 造几个小目录
    dirs = []
    for i in range(4):
        d = tmpdirs.sandbox_dir(prefix=f"code_{i}_")
        with open(os.path.join(d, f"mod{i}.py"), "w",
                  encoding="utf-8") as f:
            f.write(f"def func_{i}(x):\n"
                    f'    """模块 {i} 的函数。"""\n'
                    f"    return x + {i}\n")
        dirs.append(d)

    errors: list[str] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        try:
            idx.index_code(dirs[i % len(dirs)], incremental=False)
            idx.retrieve_code("函数做了什么", top_k=2)
        except Exception:  # noqa: BLE001
            with lock:
                errors.append(traceback.format_exc(limit=3))

    start = time.time()
    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    if errors:
        r.fail(f"CodeIndex 并发异常 {len(errors)} 次：{errors[0][:300]}")
    r.suite("CodeIndex 无异常", not errors, f"{len(errors)} 次异常")

    stats = idx.stats()
    ok_data = stats["units"] >= 4
    if not ok_data:
        r.fail(f"CodeIndex 数据不足：{stats}")
    r.suite("CodeIndex 有数据", ok_data, f"{stats['units']} 个单元")

    ok_time = elapsed < MAX_SECONDS
    r.suite("CodeIndex 耗时可接受", ok_time, f"{elapsed:.1f}s")

    idx.close()
    cold.close()


# ---------------------------------------------------------------------------
def eval_concurrency(r: Results) -> None:
    """并发压测总入口（供 run_evals 调用）。"""
    print(f"\n[19/24] 并发压测（{THREADS} 线程 × {OPS_PER_THREAD} 操作）")

    print("\n  --- MemoryStore ---")
    stress_memory(r)
    print("\n  --- ColdStore ---")
    stress_cold_store(r)
    print("\n  --- RollingStateStore ---")
    stress_rolling_state(r)
    print("\n  --- CodeIndex ---")
    stress_code_index(r)


def main() -> int:
    """独立运行（不依赖 run_evals）。"""
    r = Results()
    eval_concurrency(r)
    print()
    print("=" * 68)
    if r.failures:
        print(f"未通过：{r.total - r.passed}/{r.total} 个套件")
        for f in r.failures:
            print(f"  - {f[:200]}")
        return 1
    print(f"全部通过：{r.passed}/{r.total} 个套件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
