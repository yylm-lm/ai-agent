"""建立/更新代码索引。

用法：
    # 增量（默认，只处理改动过的文件）
    .\\venv\\Scripts\\python.exe tools\\build_code_index.py

    # 全量重建
    .\\venv\\Scripts\\python.exe tools\\build_code_index.py --full

    # 指定项目目录
    .\\venv\\Scripts\\python.exe tools\\build_code_index.py --workspace D:\\other

    # 连测试目录一起索引（默认跳过，见 code_index.SKIP_DIRS 的说明）
    .\\venv\\Scripts\\python.exe tools\\build_code_index.py --include-tests

    # 只看当前索引状态
    .\\venv\\Scripts\\python.exe tools\\build_code_index.py --stats

为什么要有这个脚本
------------------
索引要跑 20 多秒（500+ 子块要算向量）。放进 agent 启动流程会让
每次开程序都卡住，所以做成显式操作：用户想用 search_code 时再建。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# 可执行模块在 `src/`，脚本在 `scripts/` —— 两者是平级目录。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from paths import bootstrap  # noqa: E402

bootstrap()


def main() -> int:
    p = argparse.ArgumentParser(description="建立代码索引")
    p.add_argument("--workspace", default="", help="项目目录（默认 agent 所在目录）")
    p.add_argument("--full", action="store_true", help="全量重建（默认增量）")
    p.add_argument("--include-tests", action="store_true",
                   help="索引测试目录（默认跳过）")
    p.add_argument("--stats", action="store_true", help="只看索引状态")
    args = p.parse_args()

    import agent_mvp

    ws = args.workspace or None

    if args.stats:
        idx = agent_mvp._get_code_index(ws)
        if idx is None:
            print("索引不存在或为空。跑一次 build_code_index.py 建索引。")
            return 1
        from tools_fs import WORKSPACE_ROOT

        real = os.path.realpath(ws or WORKSPACE_ROOT)
        st = idx.stats(root=real)
        print("代码索引状态")
        print(f"  项目      : {real}")
        print(f"  文件      : {st['files']}")
        print(f"  单元      : {st['units']}")
        print(f"  子块      : {st['chunks']}")
        print(f"  语义检索  : {'可用' if st['semantic'] else '不可用'}")
        return 0

    print("=" * 62)
    print("建立代码索引")
    print("=" * 62)
    t = time.perf_counter()
    try:
        result = agent_mvp.build_code_index(
            ws, incremental=not args.full,
            include_tests=args.include_tests,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] {type(exc).__name__}: {exc}")
        return 1
    elapsed = time.perf_counter() - t

    print(f"  耗时      : {elapsed:.1f}s")
    print(f"  处理文件  : {result['files']}")
    print(f"  新增单元  : {result['units']}")
    print(f"  新增子块  : {result['chunks']}")
    print(f"  跳过文件  : {result['skipped']}")
    if result.get("truncated"):
        print("  [注意] 达到文件数上限，索引被截断")
    print()
    print(f"  索引总计  : {result.get('units', 0)} 单元 / "
          f"{result.get('files', 0)} 文件")
    print()
    print("现在可以用 search_code 工具做语义检索了。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
