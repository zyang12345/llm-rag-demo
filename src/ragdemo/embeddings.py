"""向量化：优先真实 embedding；没配 API 时用本地 bge-small-zh（ONNX，CPU 可跑）；再不行用 hash 兜底。

优先级：
1. 设置了 EMBED_API_KEY -> OpenAI 兼容 /embeddings 接口
2. 本地 fastembed 的 BAAI/bge-small-zh-v1.5（首次会下载约 90MB 到 .models/）
3. 纯本地 hash embedding（零依赖，只保证链路能跑，检索质量一般）
"""
import hashlib
import os
import re
from typing import List

import numpy as np

_LOCAL_CACHE = {}


class HashingEmbeddings:
    name = "local:hashing-2048"

    def __init__(self, dim: int = 2048):
        self.dim = dim

    @staticmethod
    def _features(text: str):
        t = text.lower()
        feats = []
        for tok in re.findall(r"[a-z]+|\d+(?:\.\d+)?", t):
            feats.append((f"w:{tok}", 1.0))
        cjk = re.sub(r"[^\u4e00-\u9fff]+", "", t)
        for ch in cjk:
            feats.append((f"u:{ch}", 0.5))
        for i in range(len(cjk) - 1):
            feats.append((f"b:{cjk[i:i+2]}", 1.0))
        for i in range(len(cjk) - 2):
            feats.append((f"t:{cjk[i:i+3]}", 1.0))
        return feats

    def _vec(self, text: str) -> List[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for f, w in self._features(text):
            h = hashlib.md5(f.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            v[idx] += sign * w
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v /= norm
        return v.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


class LocalBgeEmbeddings:
    """本地 bge-small-zh-v1.5（fastembed / onnxruntime），512 维，CPU 毫秒级。"""

    def __init__(self, cache_dir: str = None):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding
        self.name = "local:bge-small-zh-v1.5"
        model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=cache_dir)
        # fastembed 0.x 返回 generator；抽一次转成封装
        self._model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [np.asarray(v, dtype=np.float32).tolist() for v in self._model.embed(list(texts), batch_size=32)]

    def embed_query(self, text: str) -> List[float]:
        return np.asarray(next(iter(self._model.embed([text]))), dtype=np.float32).tolist()


class NamedEmbeddings:
    """给任意 embeddings 对象套一层，统一带 .name（OpenAIEmbeddings 是 pydantic 模型，不能动态加属性）。"""

    def __init__(self, inner, name: str):
        self.inner = inner
        self.name = name

    def embed_documents(self, texts: List[str]):
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str):
        return self.inner.embed_query(text)


def make_embeddings(settings):
    if settings.use_embed_api:
        from langchain_openai import OpenAIEmbeddings
        kwargs = {"model": settings.embed_model, "api_key": settings.embed_api_key}
        if settings.embed_base_url:
            kwargs["base_url"] = settings.embed_base_url
        return NamedEmbeddings(OpenAIEmbeddings(**kwargs), f"api:{settings.embed_model}")

    key = ("bge", settings.model_dir)
    if key in _LOCAL_CACHE:
        return _LOCAL_CACHE[key]
    try:
        emb = LocalBgeEmbeddings(cache_dir=settings.model_dir)
    except Exception as e:  # 没有 fastembed 或模型没下载成功
        print(f"[warn] 本地 bge 加载失败（{type(e).__name__}: {e}），退回 hash embedding")
        emb = HashingEmbeddings()
    _LOCAL_CACHE[key] = emb
    return emb
