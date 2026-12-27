"""看一眼切块结果：页数/块数、块长分布、任意一块长什么样。

用法（在 llm-rag-demo 目录下）：
    python tools/inspect_chunks.py        # 看第 0 块
    python tools/inspect_chunks.py 5      # 看第 5 块
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ragdemo.config import Settings  # noqa: E402
from ragdemo.pipeline import RAGPipeline  # noqa: E402


def main():
    pipe = RAGPipeline(Settings.from_env(mode="local"))
    lens = [len(c["text"]) for c in pipe.chunks]
    print(f"页数 {len(pipe.pages)}，块数 {len(pipe.chunks)}")
    print(f"块长：最短 {min(lens)}，最长 {max(lens)}，平均 {sum(lens) / len(lens):.0f}")
    print("前 5 块长度：", lens[:5])

    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    c = pipe.chunks[idx]
    print(f"\n--- 第 {idx} 块（{c['source']} 第 {c['page']} 页，共 {len(c['text'])} 字）---")
    print(c["text"])


if __name__ == "__main__":
    main()
