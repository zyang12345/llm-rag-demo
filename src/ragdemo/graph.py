"""LangGraph 工作流：retrieve -> generate -> check，校验不过就回到 retrieve（最多重试 max_retries 次）。"""
import re
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph


class RAGState(TypedDict, total=False):
    question: str
    contexts: List[Dict[str, Any]]
    answer: str
    retries: int
    check_ok: bool


def check_answer(answer: str) -> bool:
    """规则校验：非空、不是“无法回答”、必须带 [编号] 引用。"""
    ans = (answer or "").strip()
    if len(ans) < 12:
        return False
    if ans.startswith("无法根据资料回答"):
        return False
    return bool(re.search(r"\[\d+\]", ans))


def build_graph(retriever, generator, top_k: int = 5, max_retries: int = 2):
    # 默认值与 config.Settings 保持一致；实际运行时由 pipeline 显式传入 settings 的值
    """retriever(question, k) -> contexts；generator(question, contexts) -> answer。"""

    def retrieve(state: RAGState) -> RAGState:
        retries = int(state.get("retries", 0))
        k = top_k + 2 * retries          # 重试时把召回范围扩大
        return {"contexts": retriever(state["question"], k)}

    def generate(state: RAGState) -> RAGState:
        return {"answer": generator(state["question"], state.get("contexts", []))}

    def check(state: RAGState) -> RAGState:
        ok = check_answer(state.get("answer", ""))
        retries = int(state.get("retries", 0))
        if not ok:
            retries += 1
        return {"check_ok": ok, "retries": retries}

    def route(state: RAGState) -> str:
        if state.get("check_ok"):
            return "end"
        if int(state.get("retries", 0)) <= max_retries:
            return "retry"
        return "end"

    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("check", check)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "check")
    g.add_conditional_edges("check", route, {"retry": "retrieve", "end": END})
    return g.compile()
