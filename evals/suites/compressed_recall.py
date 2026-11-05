"""评估套件：eval_compressed_recall。

从 run_evals.py 拆出。原文件在重组前有 2688 行,
17 个套件混在一起，定位和修改都很费劲。
"""

from __future__ import annotations

import os
import tempfile

from support.results import Results
from data.cases import COMPRESSED_RECALL_CASES

def eval_compressed_recall(r: Results) -> None:
    """压缩后原文仍可取回。

    压缩只影响**热窗口**，不改 Checkpoint，原文仍在冷存储里。
    这条链路必须成立，否则「压缩」就等于「永久失明」。
    """
    print("\n[9/19] 压缩后仍可检索")

    import tempfile

    from langchain_core.messages import AIMessage, HumanMessage

    from cold_store import ColdStore
    from context_manager import ContextManager

    TOPICS = [
        "JVM 堆内存", "Redis 缓存", "MySQL 索引", "Kafka 消息", "Nginx 配置",
        "Docker 镜像", "K8s 调度", "Spring 循环依赖", "MyBatis 缓存",
        "gRPC 超时", "线程池参数", "GC 日志分析", "连接池泄漏", "CPU 飙高",
        "磁盘 IO", "网络抖动", "分布式锁", "幂等设计", "限流算法", "灰度发布",
    ]

    def fake_summarizer(messages, previous=""):
        return "摘要：" + " | ".join(str(m.content)[:20] for m in messages)

    bad = 0
    for total, keep, topic, note in COMPRESSED_RECALL_CASES:
        st = ColdStore(os.path.join(tempfile.mkdtemp(), f"cr{total}{keep}.db"))
        hist = []
        for i in range(total):
            t = TOPICS[i % len(TOPICS)]
            hist.append(HumanMessage(f"第{i}轮：{t} 该怎么排查？"))
            hist.append(AIMessage(f"第{i}轮回答：{t} 的排查要点是 A、B、C。"))
        st.index_turns("t", hist)

        cm = ContextManager(summarize_at_tokens=300,
                            summarize_keep_turns=keep)
        view = cm.build_view(hist, thread_id="t", summarize=fake_summarizer)

        # 前提：确实发生了压缩，且该主题确实在窗口外
        compressed = view["compressed"]
        hot = " ".join(str(m.content) for m in view["messages"])
        outside = topic not in hot

        res = st.retrieve_turns("t", f"{topic} 怎么排查", top_k=2)
        hit = any(topic in x["rendered"] for x in res)

        if not compressed:
            bad += 1
            r.fail(f"{note}: 未触发压缩，无法验证")
        elif not outside:
            # 主题还在窗口里，这条样本没验证到「压缩后取回」
            bad += 1
            r.fail(f"{note}: {topic!r} 仍在热窗口内，样本无效")
        elif not hit:
            bad += 1
            r.fail(f"{note}: {topic!r} 被压掉后检索不回来")
    r.suite("压缩后原文仍可检索", bad == 0,
            f"{len(COMPRESSED_RECALL_CASES)} 条样本")



