"""把整条链路串起来：加载 PDF -> 切分 -> 向量化 -> FAISS -> LangGraph 问答。"""
import time
from typing import Dict, List

from .chunking import chunk_pages
from .config import Settings
from .embeddings import make_embeddings
from .graph import build_graph
from .llm import generate_answer, make_chat
from .loaders import load_pdfs
from .store import VectorStore


class RAGPipeline:
    def __init__(self, settings: Settings, pages: List[Dict] = None):
        self.settings = settings
        t0 = time.perf_counter()
        self.pages = pages if pages is not None else load_pdfs(settings.data_dir)
        self.chunks = chunk_pages(self.pages, settings.chunk_size, settings.chunk_overlap)
        self.embeddings = make_embeddings(settings)
        self.store = VectorStore(self.chunks, self.embeddings)
        self.chat = make_chat(settings)
        if hasattr(self.chat, "fit_corpus"):
            self.chat.fit_corpus(self.chunks)
        self.build_ms = (time.perf_counter() - t0) * 1000
        self.app = build_graph(self.store.search, self._generate,
                               top_k=settings.top_k, max_retries=settings.max_retries)

    def _generate(self, question: str, contexts) -> str:
        return generate_answer(self.chat, question, contexts)

    def ask(self, question: str) -> Dict:
        t0 = time.perf_counter()
        out = self.app.invoke({"question": question, "retries": 0})
        ms = (time.perf_counter() - t0) * 1000
        return {
            "question": question,
            "answer": out.get("answer", ""),
            "contexts": out.get("contexts", []),
            "retries": int(out.get("retries", 0)),
            "check_ok": bool(out.get("check_ok", False)),
            "latency_ms": ms,
        }
