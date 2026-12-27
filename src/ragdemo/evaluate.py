"""离线/在线评测：hit@k、MRR、答案准确率、引用率、平均时延；支持 chunk_size x top_k 网格对比。"""
import csv
import json
import os
import re
import time
from typing import Dict, List


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[\u2010-\u2015~～]", "-", s)
    s = re.sub(r"\s+", "", s)
    return s


def has_gold(text: str, gold: List[str]) -> bool:
    n = normalize(text)
    return any(normalize(g) in n for g in gold)


def evaluate_pipeline(pipeline, qa: List[Dict]) -> Dict:
    hits, mrrs, accs, cites, lats, retries = [], [], [], [], [], []
    details = []
    for item in qa:
        out = pipeline.ask(item["question"])
        contexts = out["contexts"]
        rank = 0
        for i, c in enumerate(contexts, start=1):
            if has_gold(c["text"], item["gold"]):
                rank = i
                break
        hit = 1.0 if rank > 0 else 0.0
        mrr = 1.0 / rank if rank > 0 else 0.0
        acc = 1.0 if has_gold(out["answer"], item["gold"]) else 0.0
        cite = 1.0 if re.search(r"\[\d+\]", out["answer"]) else 0.0
        hits.append(hit); mrrs.append(mrr); accs.append(acc); cites.append(cite)
        lats.append(out["latency_ms"]); retries.append(out["retries"])
        details.append({
            "id": item.get("id"), "question": item["question"], "gold": item["gold"],
            "answer": out["answer"], "hit": bool(hit), "first_gold_rank": rank,
            "gold_in_answer": bool(acc), "retries": out["retries"],
            "top_contexts": [{"source": c["source"], "page": c["page"], "score": round(c["score"], 4)} for c in contexts],
        })
    n = len(qa)
    return {
        "n": n,
        "hit@k": round(sum(hits) / n, 3),
        "mrr": round(sum(mrrs) / n, 3),
        "answer_acc": round(sum(accs) / n, 3),
        "cite_rate": round(sum(cites) / n, 3),
        "avg_ms": round(sum(lats) / n, 1),
        "avg_retries": round(sum(retries) / n, 2),
        "details": details,
    }


def run_grid(mode: str, chunk_sizes: List[int], top_ks: List[int], qa_path: str, out_dir: str) -> List[Dict]:
    from .config import DATA_DIR, Settings
    from .loaders import load_pdfs
    from .pipeline import RAGPipeline

    qa = json.load(open(qa_path, encoding="utf-8"))
    pages = load_pdfs(DATA_DIR)
    rows = []
    for cs in chunk_sizes:
        overlap = max(20, cs // 10)
        for k in top_ks:
            settings = Settings.from_env(mode=mode, chunk_size=cs, chunk_overlap=overlap, top_k=k)
            pipeline = RAGPipeline(settings, pages=pages)
            res = evaluate_pipeline(pipeline, qa)
            row = {
                "chunk_size": cs, "overlap": overlap, "top_k": k,
                "pages": len(pages), "chunks": len(pipeline.chunks),
                "hit@k": res["hit@k"], "mrr": res["mrr"], "answer_acc": res["answer_acc"],
                "cite_rate": res["cite_rate"], "avg_ms": res["avg_ms"], "avg_retries": res["avg_retries"],
                "n": res["n"],
                "llm": "api:" + settings.chat_model if settings.use_chat_api else "local:extractive",
                "embed": getattr(pipeline.embeddings, "name", "unknown"),
            }
            rows.append(row)
            print(f"[eval] chunk={cs}/{overlap} top_k={k} chunks={len(pipeline.chunks)} "
                  f"hit@{k}={row['hit@k']:.3f} mrr={row['mrr']:.3f} acc={row['answer_acc']:.3f} "
                  f"cite={row['cite_rate']:.3f} {row['avg_ms']:.0f}ms")
            # 保存每个配置的明细，方便看 bad case
            with open(os.path.join(out_dir, f"details_c{cs}_k{k}.json"), "w", encoding="utf-8") as f:
                json.dump({"config": row, "items": res["details"]}, f, ensure_ascii=False, indent=2)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    best = max(rows, key=lambda r: (r["hit@k"], r["answer_acc"], r["mrr"], -r["avg_ms"]))
    lines = ["# 评测结果", "",
             f"语料：{rows[0]['pages']} 页 PDF；测试集：{rows[0]['n']} 题；生成器：{rows[0]['llm']}；向量：{rows[0]['embed']}", "",
             "| chunk / overlap | top_k | 块数 | hit@k | MRR | 答案准确率 | 引用率 | 平均时延(ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['chunk_size']} / {r['overlap']} | {r['top_k']} | {r['chunks']} | {r['hit@k']:.3f} | "
                     f"{r['mrr']:.3f} | {r['answer_acc']:.3f} | {r['cite_rate']:.3f} | {r['avg_ms']:.0f} |")
    lines += ["", f"综合 best：chunk={best['chunk_size']}/{best['overlap']}，top_k={best['top_k']}，"
                  f"hit@k={best['hit@k']:.3f}，答案准确率={best['answer_acc']:.3f}。"]
    open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return rows
