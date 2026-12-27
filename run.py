"""命令行入口：ask 单问 / eval 网格评测。

用法：
    python run.py ask "BackgroundTasks 这个类本身直接来自 Starlette 的哪个模块？"
    python run.py eval
    python run.py eval --chunk-sizes 300,500,1000 --top-ks 3,5
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from ragdemo.config import EVAL_DIR, Settings  # noqa: E402
from ragdemo.pipeline import RAGPipeline  # noqa: E402


def cmd_ask(args):
    settings = Settings.from_env(mode=args.mode, chunk_size=args.chunk_size,
                                 chunk_overlap=args.chunk_overlap, top_k=args.top_k)
    pipe = RAGPipeline(settings)
    print(f"[配置] {settings.label}")
    print(f"[向量] {getattr(pipe.embeddings, 'name', '?')}")
    print(f"[建库] {len(pipe.pages)} 页 -> {len(pipe.chunks)} 块，用时 {pipe.build_ms:.0f} ms")
    if not settings.use_chat_api:
        print("[提示] 当前未配置 CHAT_API_KEY，生成器是离线抽取式替身（只验证链路，不是大模型回答）。")
    out = pipe.ask(args.question)
    print("\n问题：" + out["question"])
    print("回答：" + out["answer"])
    print(f"\n校验通过：{out['check_ok']}  重试次数：{out['retries']}  耗时：{out['latency_ms']:.1f} ms")
    print("检索到的片段：")
    for i, c in enumerate(out["contexts"], start=1):
        preview = c["text"].replace("\n", " ")[:90]
        print(f"  [{i}] {c['source']} 第{c['page']}页  score={c['score']:.3f}  {preview}...")


def cmd_eval(args):
    from ragdemo.evaluate import run_grid
    cs = [int(x) for x in args.chunk_sizes.split(",") if x.strip()]
    ks = [int(x) for x in args.top_ks.split(",") if x.strip()]
    out_dir = os.path.join(EVAL_DIR)
    os.makedirs(out_dir, exist_ok=True)
    rows = run_grid(args.mode, cs, ks, os.path.join(out_dir, "qa_set.json"), out_dir)
    print("\n" + open(os.path.join(out_dir, "results.md"), encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser(description="最小可用 RAG + LangGraph 问答 Demo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("ask", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--mode", choices=["auto", "api", "local"], default="auto",
                       help="auto=有 Key 用 API，否则离线替身；api=强制真实模型；local=强制离线")
        p.add_argument("--chunk-size", type=int, default=300)
        p.add_argument("--chunk-overlap", type=int, default=30)
        p.add_argument("--top-k", type=int, default=5)

    ap_ask = sub.choices["ask"]
    ap_ask.add_argument("question")

    ap_eval = sub.choices["eval"]
    ap_eval.add_argument("--chunk-sizes", default="300,500,1000")
    ap_eval.add_argument("--top-ks", default="3,5")

    args = ap.parse_args()
    if args.cmd == "ask":
        cmd_ask(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
