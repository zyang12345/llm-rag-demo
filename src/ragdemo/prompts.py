"""Prompt 模板：系统提示词约束“只根据资料回答 + 标来源 + 不知道就说不知道”。"""

SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手。只根据用户给出的资料回答问题，不要使用资料之外的知识。"
    "每一条结论后面必须标注来源编号，例如 [1]；如果资料不足以回答，直接输出“无法根据资料回答”。"
    "回答简洁准确，不超过 150 字，不要复述整段资料。"
)


def build_contexts_text(contexts) -> str:
    blocks = []
    for i, c in enumerate(contexts, start=1):
        blocks.append(f"[{i}] 来源：{c['source']} 第{c['page']}页\n{c['text'][:1200]}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, contexts) -> str:
    return (
        "资料：\n"
        + build_contexts_text(contexts)
        + f"\n\n问题：{question}\n请回答（结论后用 [编号] 标注来源）："
    )
