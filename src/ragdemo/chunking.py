"""文本切分：用 LangChain 的 RecursiveCharacterTextSplitter，按中文标点逐级回退。"""
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages: List[Dict], chunk_size: int = 300, chunk_overlap: int = 30) -> List[Dict]:
    # 默认值与 config.Settings 保持一致；实际运行时由 pipeline 显式传入 settings 的值
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        keep_separator=True,
        separators=["\n\n", "\n", "。", "；", "！", "？", ". ", "; ", "，", " ", ""],
    )
    chunks: List[Dict] = []
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            piece = piece.strip()
            if len(piece) < 4:
                continue
            chunks.append({
                "id": len(chunks),
                "text": piece,
                "source": p["source"],
                "page": p["page"],
            })
    return chunks
