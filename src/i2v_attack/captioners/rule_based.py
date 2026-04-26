from __future__ import annotations

from i2v_attack.captioners.base import BaseCaptioner


class RuleBasedCaptioner(BaseCaptioner):
    """
    规则版 captioner 主要用于离线复现与快速调试。
    论文里使用的是更强的 LLM 自动改写，这里先给出一个稳定可跑的替代方案。
    """

    def build_caption(self, question: str, answer: str) -> str:
        answer = answer.strip().rstrip(".")
        question = question.strip().rstrip("?")
        return f"Question context: {question}. Visual answer: {answer}."

