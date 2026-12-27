"""生成器：真实大模型（OpenAI 兼容接口）或离线抽取式替身。

离线替身不是大模型：它从检索到的资料片段里挑与问题最相关的句子，拼成带 [编号] 的回答。
它只用来在“没有 API Key”时把 检索 -> 生成 -> 校验 -> 重试 的链路跑通、并测检索质量；
真正体验大模型生成，设置 CHAT_API_KEY 后重跑同一条命令即可，代码不用改。
"""
import re
from typing import Dict, List

from .prompts import SYSTEM_PROMPT, build_user_prompt

CTX_RE = re.compile(
    r"\[(\d+)\] 来源：(.+?) 第(\d+)页\n(.*?)(?=\n\n\[\d+\] 来源：|\n\n问题：|\Z)", re.S
)
Q_RE = re.compile(r"\n\n问题：(.*?)\n请回答", re.S)

NUM_Q = re.compile(r"多少|几|范围|区间|取值|何值|何时|哪年|规模|多长|多高|比例")
WHY_Q = re.compile(r"为什么|为何|原因|依据|怎么理解")
ENTITY_Q = re.compile(r"哪个|哪一种|哪种|哪条|哪些|哪项|什么(?!时候|时)|叫什么")
CODE_TOK = re.compile(r"[A-Za-z][A-Za-z0-9_\[\]\./\-]{2,}")
CAUSE = re.compile(r"因为|由于|为了|使得|从而|充分|便于|旨在|重点|适合|有利于|避免|防止|缓解|平衡|兼顾|导致")


def _tokens(text: str) -> set:
    t = text.lower()
    toks = set()
    for w in re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", text):
        toks.add(w.lower())
        # CamelCase 子词拆分：TestClient -> test/client，CORSMiddleware -> cors/middleware
        for p in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+", w):
            if len(p) >= 2:
                toks.add(p.lower())
    cjk = re.sub(r"[^\u4e00-\u9fff]+", "", t)
    toks.update(cjk[i:i + 2] for i in range(len(cjk) - 1))
    return toks


def _tok_weight(t: str) -> float:
    if re.match(r"^\d", t):
        return 2.5
    if re.match(r"^[a-z]+$", t):
        return 2.0
    return 1.0


class APIChat:
    def __init__(self, settings):
        from langchain_openai import ChatOpenAI
        kwargs = dict(model=settings.chat_model, api_key=settings.chat_api_key,
                      temperature=settings.temperature)
        if settings.chat_base_url:
            kwargs["base_url"] = settings.chat_base_url
        self.name = f"api:{settings.chat_model}"
        self.llm = ChatOpenAI(**kwargs)

    def generate(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage
        resp = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        content = resp.content
        if isinstance(content, list):
            parts = []
            for x in content:
                parts.append(x.get("text", "") if isinstance(x, dict) else str(x))
            content = "".join(parts)
        return str(content).strip()


class ExtractiveChat:
    name = "local:extractive"

    def __init__(self):
        self._idf = {}          # 语料级 token IDF，fit_corpus 后启用；没启用就按 1.0 计

    def fit_corpus(self, chunks: List[Dict]) -> None:
        """用全库文本统计 IDF：常见词（如 FastAPI、可以）权重低，稀有术语（如 CORSMiddleware）权重高。"""
        import math
        from collections import Counter
        df = Counter()
        n = 0
        for c in chunks:
            n += 1
            df.update(_tokens(c["text"]))
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._idf.setdefault("__default__", 1.0)

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[。！？；!?;])|\n|(?<=\.)\s+", text)
        out = []
        for p in parts:
            p = re.sub(r"\s+", " ", p).strip(" -•|")
            if not p:
                continue
            compact = p.replace(" ", "")
            if len(compact) < 10:          # 跳过“3.学习系数c1”这类只有标题的碎片
                continue
            if p.endswith(("：", ":")):     # 跳过引导句
                continue
            if p.startswith("【") and len(compact) < 26:   # 跳过小标题（如“【CORS（跨域资源共享）】”）
                continue
            if p.startswith(("#", "###", "|", "```")):
                continue
            out.append(p)
        return out

    def _score(self, sent: str, q_toks: set, numeric_q: bool, why_q: bool) -> float:
        s_toks = _tokens(sent)
        inter = q_toks & s_toks
        has_digit = bool(re.search(r"\d", sent))
        if not inter and not (numeric_q and has_digit):
            return 0.0
        entity_q = bool(ENTITY_Q.search(self._cur_question))
        if self._idf:
            default = self._idf.get("__default__", 1.0)
            score = sum(self._idf.get(t, default) for t in inter)
            # 稀有术语（英文标识符/数字）命中额外加权
            score += 0.5 * sum(1 for t in inter if re.match(r"^[a-z]{3,}$", t))
        else:
            score = sum(_tok_weight(t) for t in inter)
        # 数字/型号命中更值钱
        if re.search(r"[A-Za-z]{2,}|\d", sent):
            score += 0.5
        if numeric_q and has_digit:
            score += 2.5
        if why_q and CAUSE.search(sent):
            score += 2.5
        if entity_q and CODE_TOK.search(sent):
            score += 3.0            # 问“哪个类/参数/路径”时，带代码标识符的句子更可能是答案
        # 长度轻微惩罚，避免长段落总是赢
        score /= (1 + 0.012 * len(sent)) ** 0.5
        return score

    def _answer(self, contexts: List[Dict], question: str) -> str:
        self._cur_question = question
        q_toks = _tokens(question)
        numeric_q = bool(NUM_Q.search(question))
        why_q = bool(WHY_Q.search(question))
        cands = []
        for idx, c in enumerate(contexts, start=1):
            for sent in self._split_sentences(c["text"])[:60]:
                s = self._score(sent, q_toks, numeric_q, why_q)
                if s > 0:
                    cands.append((s, idx, sent))
        if not cands:
            return "无法根据资料回答。"
        cands.sort(key=lambda x: -x[0])
        chosen = []
        seen = []
        for s, idx, sent in cands:
            toks = _tokens(sent)
            if any(len(toks & prev) / max(1, len(toks | prev)) > 0.55 for prev in seen):
                continue        # 去重：语义几乎相同的句子只留一条
            chosen.append((idx, sent))
            seen.append(toks)
            if len(chosen) == 3:
                break
        if not chosen:
            return "无法根据资料回答。"
        chosen.sort(key=lambda x: x[0])
        pieces = []
        for idx, sent in chosen:
            if len(sent) > 180:
                sent = sent[:178] + "…"
            pieces.append(f"{sent} [{idx}]")
        return "根据资料：" + "；".join(pieces) + "。"

    def generate(self, system: str, user: str) -> str:
        contexts = []
        for m in CTX_RE.finditer(user):
            contexts.append({"text": m.group(4), "source": m.group(2), "page": int(m.group(3))})
        if not contexts:
            return "无法根据资料回答。"
        qm = Q_RE.search(user)
        question = qm.group(1) if qm else ""
        return self._answer(contexts, question)


def make_chat(settings):
    if settings.use_chat_api:
        return APIChat(settings)
    return ExtractiveChat()


def generate_answer(chat, question: str, contexts) -> str:
    return chat.generate(SYSTEM_PROMPT, build_user_prompt(question, contexts))
