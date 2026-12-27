"""PDF 加载与文本清洗：每个 PDF 的每一页 -> 一条 page 记录。

处理一个常见小坑：很多幻灯片只有一行字（“DE 参数分析”“种群数量 np 20-100”），
单独成块时向量相似度会很高但没有答案。这里把这类短页当作“标题前缀”，合并到紧随其后的正文页，
既保留标题信息，又避免标题页抢占 top-k。
"""
import os
import re
from typing import Dict, List

from pypdf import PdfReader

SHORT_PAGE_CHARS = 25   # 少于这个字符数视为标题/过渡页


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("ﬃ", "ffi")
    # 英文换行断词：interac-\ntion -> interaction（数字/中文不合并，避免把 0.4-0.7 拆坏）
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def load_pdfs(data_dir: str) -> List[Dict]:
    pages: List[Dict] = []
    for fn in sorted(os.listdir(data_dir)):
        if not fn.lower().endswith(".pdf"):
            continue
        reader = PdfReader(os.path.join(data_dir, fn))
        pending: List[str] = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = clean_text(page.extract_text() or "")
            except Exception:
                text = ""
            if len(text) < 6:          # 空白页 / 纯图页
                continue
            if len(text) < SHORT_PAGE_CHARS:   # 标题 / 过渡页，挂到下一页
                pending.append(text)
                continue
            if pending:
                text = "\n".join(pending + [text])
                pending = []
            pages.append({"source": fn, "page": i, "text": text})
        # 文件末尾仍为短页，单独保留一份（避免信息丢失），但不挂到下一个文件
        if pending:
            pages.append({"source": fn, "page": i, "text": "\n".join(pending)})
    return pages
