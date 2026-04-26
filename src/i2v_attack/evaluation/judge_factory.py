from __future__ import annotations

from i2v_attack.config import JudgeModelConfig
from i2v_attack.evaluation.deepseek_judge import DeepSeekAnswerJudge
from i2v_attack.evaluation.openai_judge import OpenAIAnswerJudge


def build_answer_judge(config: JudgeModelConfig):
    if config.type == "openai":
        return OpenAIAnswerJudge(config)
    if config.type == "deepseek":
        return DeepSeekAnswerJudge(config)
    raise ValueError(f"不支持的 judge_model.type: {config.type}")
