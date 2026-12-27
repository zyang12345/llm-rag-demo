"""向量库：FAISS 向量检索 + BM25 关键词检索，用 RRF（倒数排名融合）做混合检索。

- dense：bge / OpenAI embedding 的余弦相似度（FAISS IndexFlatIP）
- sparse：BM25（中文按字 bigram + 英文单词/数字），擅长型号、数字、专有名词
- hybrid：两路排名做 RRF 融合；RRF 不需要两路分数量纲一致，工程上最稳
"""
import math
import re
from collections import Counter
from typing import Dict, List

import faiss
import numpy as np


def lexical_tokens(text: str) -> List[str]:
    t = text.lower()
    toks = re.findall(r"[a-z]+|\d+(?:\.\d+)?", t)
    cjk = re.sub(r"[^\u4e00-\u9fff]+", "", t)
    toks += [cjk[i:i + 2] for i in range(len(cjk) - 1)]
    return toks


class VectorStore:
    def __init__(self, chunks: List[Dict], embeddings):
        self.chunks = chunks
        self.embeddings = embeddings
        vecs = np.asarray(embeddings.embed_documents([c["text"] for c in chunks]), dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] == 0:
            raise ValueError("没有可入库的文本块")
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])   # 内积；向量归一化后等价于余弦相似度
        self.index.add(vecs)

        # BM25 统计量
        self.doc_tokens = [Counter(lexical_tokens(c["text"])) for c in chunks]
        self.doc_lens = [sum(t.values()) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        df = Counter()
        for t in self.doc_tokens:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def _bm25_scores(self, query: str) -> List[float]:
        q = set(lexical_tokens(query))
        k1, b = 1.2, 0.75
        scores = []
        for i, tf in enumerate(self.doc_tokens):
            s = 0.0
            dl = self.doc_lens[i]
            for w in q:
                f = tf.get(w, 0)
                if not f:
                    continue
                s += self.idf.get(w, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
            scores.append(s)
        return scores

    def search(self, query: str, k: int, mode: str = "hybrid",
               dense_weight: float = 0.6, rrf_k: int = 60) -> List[Dict]:
        k = max(1, min(int(k), len(self.chunks)))
        n = len(self.chunks)
        cand = min(n, max(60, k * 10))

        q = np.asarray([self.embeddings.embed_query(query)], dtype=np.float32)
        faiss.normalize_L2(q)
        dense_scores, dense_idx = self.index.search(q, cand)
        dense_rank = {int(i): r for r, i in enumerate(dense_idx[0], start=1) if i >= 0}
        dense_val = {int(i): float(s) for s, i in zip(dense_scores[0], dense_idx[0]) if i >= 0}

        if mode == "dense":
            order = [i for i in dense_idx[0] if i >= 0][:k]
            return [dict(self.chunks[i], score=round(dense_val[i], 4)) for i in order]

        bm = self._bm25_scores(query)
        sparse_order = sorted(range(n), key=lambda i: (-bm[i], i))[:cand]
        sparse_rank = {i: r for r, i in enumerate(sparse_order, start=1)}
        if mode == "sparse":
            return [dict(self.chunks[i], score=round(bm[i], 3)) for i in sparse_order[:k]]

        fused = {}
        for i in set(dense_rank) | set(sparse_rank):
            dr = dense_rank.get(i, cand + 100)
            sr = sparse_rank.get(i, cand + 100)
            fused[i] = (dense_weight / (rrf_k + dr) + (1 - dense_weight) / (rrf_k + sr))
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        out = []
        for i, s in top:
            c = dict(self.chunks[i])
            c["score"] = round(float(s), 4)
            c["dense"] = round(dense_val.get(i, 0.0), 3)
            c["bm25"] = round(bm[i], 2)
            out.append(c)
        return out
