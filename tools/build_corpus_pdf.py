"""把公开语料 FastAPI 官方中文教程（Markdown 源码）排成一份 PDF，作为 RAG 的 PDF 语料。

语料来源：https://github.com/fastapi/fastapi 的 docs/zh/docs/tutorial（MIT 协议），
已随项目放在 corpus_src/fastapi-zh/tutorial/ 下；重新执行本脚本即可重建 data/fastapi_zh_tutorial.pdf。

清洗规则：
  - 去掉 docs_src 代码引入标记、图片、HTML 标签
  - 把 /// tip | 提示 这类提示块改成“提示：”段落
  - Markdown 链接只保留文字，去掉 ** / ` 等强调符号
每篇文档之间分页，方便检索命中后按页定位来源。
"""
import os
import re

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "corpus_src", "fastapi-zh", "tutorial")
PDF = os.path.join(BASE, "data", "fastapi_zh_tutorial.pdf")

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

body = ParagraphStyle("body", fontName="STSong-Light", fontSize=10, leading=16,
                      wordWrap="CJK", spaceAfter=3)
head = ParagraphStyle("head", fontName="STSong-Light", fontSize=14, leading=21,
                      spaceBefore=4, spaceAfter=10)


def esc(line: str) -> str:
    return line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def clean_markdown(md: str) -> str:
    out = []
    for line in md.splitlines():
        s = line.rstrip()
        # 代码引入标记 {* ../../docs_src/... *}
        if re.match(r"^\s*\{\*.*\*\}\s*$", s):
            continue
        # 提示块 /// tip | 提示  /  /// warning | 警告 ...
        m = re.match(r"^\s*///\s*\w+\s*\|\s*(.+?)\s*$", s)
        if m:
            out.append("")
            out.append(f"【{m.group(1)}】")
            continue
        if re.match(r"^\s*///\s*$", s):
            out.append("")
            continue
        # 代码围栏行
        if re.match(r"^\s*```", s):
            continue
        # 图片
        s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
        # 链接 [text](url)
        s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
        # HTML 标签
        s = re.sub(r"<[^>]+>", "", s)
        # 标题锚点 { #xxx } / { .md ... }
        s = re.sub(r"\{\s*[#.][^}]*\}", "", s)
        # 标题前缀
        s = re.sub(r"^\s{0,3}#{1,6}\s*", "", s)
        # 强调与行内代码
        s = s.replace("**", "").replace("__", "").replace("`", "")
        s = re.sub(r"[ \t]+", " ", s).strip()
        if s:
            out.append(s)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_files():
    entries = []
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith(".md"):
                entries.append(os.path.join(root, f))

    def key(p):
        rel = os.path.relpath(p, SRC).replace("\\", "/")
        # 入门文档优先，之后按路径字典序
        first = ["index.md", "first-steps.md"]
        return (0 if rel in first else 1, rel)

    return sorted(entries, key=key)


def main():
    story = []
    n_files = 0
    for i, path in enumerate(iter_files()):
        raw = open(path, encoding="utf-8").read()
        text = clean_markdown(raw)
        if not text:
            continue
        title = text.split("\n", 1)[0][:60]
        if i > 0:
            story.append(PageBreak())
        story.append(Paragraph("【" + esc(title) + "】", head))
        for block in [b.strip() for b in re.split(r"\n\n+", text) if b.strip()]:
            # 去掉重复的首行标题
            lines = block.split("\n")
            if lines[0][:40] == title[:40]:
                lines = lines[1:]
            if not lines:
                continue
            story.append(Paragraph("<br/>".join(esc(x) for x in lines), body))
            story.append(Spacer(1, 2))
        n_files += 1

    doc = SimpleDocTemplate(PDF, pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                            topMargin=1.9 * cm, bottomMargin=1.9 * cm,
                            title="FastAPI 官方中文教程（docs/zh/docs/tutorial）",
                            author="FastAPI 官方中文教程（MIT License）")
    doc.build(story)
    print(f"written {PDF}, {os.path.getsize(PDF)} bytes, {n_files} docs")


if __name__ == "__main__":
    main()
