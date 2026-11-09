"""验证 B3 耗时软告警**真的会出现**。

为什么不能用「破坏→变红」的方式验证
----------------------------------
B3 的契约就是「**软告警，不改变退出码**」——CI 机器性能不可控，
硬失败会误伤无关改动。所以把告警逻辑删掉，评估仍然返回 0。
实测确认过：破坏 `if elapsed >= limit:` 后评估 exit=0（MISSED）。

这不代表样本是假保护，而是**验证方法要换**：不能看退出码，
要看**输出里有没有那行告警**。

做法：用 `AGENT_EVAL_SLOW_SECONDS=0.1`（任何一次运行都必然超阈值）
跑一遍全量评估，断言 stdout 里出现 `[慢]` 与 `总耗时`。

用法：
    .\\venv\\Scripts\\python.exe evals\\checks\\verify_slow_warning.py
退出码 0 = 告警确实会出现；非 0 = 告警失效。
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
PY = sys.executable


def main() -> int:
    print("=" * 68)
    print("验证耗时软告警（B3）")
    print("=" * 68)

    env = dict(os.environ)
    env["AGENT_EVAL_SLOW_SECONDS"] = "0.1"      # 必然超阈值
    env["PYTHONIOENCODING"] = "utf-8"

    print("\n用 AGENT_EVAL_SLOW_SECONDS=0.1 跑一遍全量评估…")
    proc = subprocess.run(
        [PY, "evals/run_evals.py"], cwd=ROOT, capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=1800, env=env)

    out = proc.stdout
    checks = [
        ("总耗时行", "总耗时：" in out),
        ("[慢] 告警", "[慢]" in out),
        ("提示数值", "0 秒" in out or "0.1" in out or "超过" in out),
        ("退出码仍为 0（软告警不改结果）", proc.returncode == 0),
    ]

    failed = 0
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            failed += 1

    # 打印实际看到的那几行，便于人工核对
    relevant = [ln for ln in out.splitlines()
                if "总耗时" in ln or "[慢]" in ln or "这不是失败" in ln]
    if relevant:
        print("\n实际输出：")
        for ln in relevant:
            print(f"   {ln}")
    else:
        print("\n（没有找到任何耗时相关输出）")
        print("stdout 尾部：", out[-300:] if out else "(空)")

    print()
    if failed:
        print(f"FAILED: {failed} 项未通过")
        return 1
    print("ALL PASS: 软告警确实会出现，且不改变退出码")
    return 0


if __name__ == "__main__":
    sys.exit(main())
