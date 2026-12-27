"""看一眼发给模型的 prompt 长什么样：system 提示 + 编号资料 + 问题。

用法（在 llm-rag-demo 目录下）：
    python tools/inspect_prompt.py
    python tools/inspect_prompt.py "你的问题"
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ragdemo.config import Settings  # noqa: E402
from ragdemo.pipeline import RAGPipeline  # noqa: E402
from ragdemo.prompts import SYSTEM_PROMPT, build_user_prompt  # noqa: E402


def main():
    q = sys.argv[1] if len(sys.argv) > 1 else "BackgroundTasks 这个类本身直接来自 Starlette 的哪个模块？"
    pipe = RAGPipeline(Settings.from_env(mode="local"))
    ctx = pipe.store.search(q, 3)
    print("=== SYSTEM PROMPT（给模型的规矩）===")
    print(SYSTEM_PROMPT)
    print("\n=== USER PROMPT（资料 + 问题，这里是前 1200 字）===")
    u = build_user_prompt(q, ctx)
    print(u[:1200])
    print("\n... 完整长度", len(u), "字")


if __name__ == "__main__":
    main()
