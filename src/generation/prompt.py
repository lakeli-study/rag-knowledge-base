"""
Prompt 模板模块。

防幻觉第二道防线：强约束 LLM 只依据上下文作答，
上下文不足时使用固定拒答话术，并要求附来源编号。

复用说明：
    第 2 周代码 E:/RAG入门.py/RAG基础链路串联.py 的 Prompt 模板
    （"只根据以下上下文回答""没有答案回答未找到相关信息"）
    被强化后写入本模块，增加了来源编号与禁止编造的硬约束。
"""
from __future__ import annotations

import config

SYSTEM_PROMPT = """你是一个文档问答助手。严格遵守以下规则：
1. 只依据提供的【上下文】回答用户问题，绝不利用你的内部知识补充。
2. 如果上下文中没有足够信息回答，必须原样输出：{refusal}
3. 每个结论后标注来源编号，如 [片段1]。
4. 不要编造任何事实、数字或出处。
""".strip()

USER_PROMPT_TEMPLATE = """【上下文】
{context}

【用户问题】
{question}

请按系统规则回答。"""


def build_messages(question: str, context: str) -> list[dict[str, str]]:
    """
    拼接系统 Prompt + 用户 Prompt，返回消息列表（OpenAI/zhipu 通用格式）。

    Args:
        question: 用户提问。
        context: 带编号的检索上下文；为空时应触发拒答。

    Returns:
        [{"role": "system"/"user", "content": ...}, ...]
    """
    system = SYSTEM_PROMPT.format(refusal=config.REFUSAL_ANSWER)
    user = USER_PROMPT_TEMPLATE.format(context=context, question=question)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def needs_refusal(context: str) -> bool:
    """上下文为空时是否需要直接拒答（避免无意义的 LLM 调用）。"""
    return not context or not context.strip()
