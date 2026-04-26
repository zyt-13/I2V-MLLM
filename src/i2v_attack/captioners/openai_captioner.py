from __future__ import annotations

from i2v_attack.captioners.base import BaseCaptioner


class OpenAICaptioner(BaseCaptioner):
    """
    使用外部 LLM 将 QA 对改写为适合图像代理模型编码的 caption。
    这里采用官方 Python SDK 的 Responses API 形式，便于后续继续对齐论文设置。
    """

    def __init__(self, model_name: str, temperature: float = 0.0) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("请安装 openai 依赖：pip install -e .[openai]") from exc

        self.client = OpenAI()
        self.model_name = model_name
        self.temperature = temperature

    def build_caption(self, question: str, answer: str) -> str:
        prompt = (
            "Rewrite the following question-answer pair as one concise visual caption. "
            "Only describe visible content and avoid speculation.\n"
            f"Question: {question}\n"
            f"Answer: {answer}"
        )
        response = self.client.responses.create(
            model=self.model_name,
            temperature=self.temperature,
            input=[{"role": "user", "content": prompt}],
        )
        return response.output_text.strip()
