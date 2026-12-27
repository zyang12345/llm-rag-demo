"""对比三种检索模式：dense（纯向量）/ sparse（纯 BM25 关键词）/ hybrid（两路融合）。

用法（在 llm-rag-demo 目录下）：
    python tools/inspect_retrieval.py "BackgroundTasks 这个类本身直接来自 Starlette 的哪个模块？"
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ragdemo.config import Settings  # noqa: E402
from ragdemo.pipeline import RAGPipeline  # noqa: E402


def main():
    q = sys.argv[1] if len(sys.argv) > 1 else "BackgroundTasks 这个类本身直接来自 Starlette 的哪个模块？"
    pipe = RAGPipeline(Settings.from_env(mode="local"))
    print("问题：", q)
    for mode in ("dense", "sparse", "hybrid"):
        res = pipe.store.search(q, 5, mode=mode)
        print(f"\n== {mode} ==")
        for i, c in enumerate(res, 1):
            extra = ""
            if mode == "hybrid":
                extra = f"  dense={c.get('dense')} bm25={c.get('bm25')}"
            preview = c["text"].replace("\n", " ")[:60]
            print(f"  {i}. 第{c['page']}页 score={c['score']}{extra} | {preview}")


if __name__ == "__main__":
    main()
