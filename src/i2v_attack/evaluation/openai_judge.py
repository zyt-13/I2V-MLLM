from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from i2v_attack.config import JudgeModelConfig


@dataclass
class JudgeDecision:
    is_correct: bool
    short_reason: str


def summarize_judged_predictions(predictions: list[dict[str, Any]]) -> dict[str, float]:
    if not predictions:
        return {
            "num_samples": 0.0,
            "clean_accuracy": 0.0,
            "adv_accuracy": 0.0,
            "attack_success_rate": 0.0,
            "answer_change_rate": 0.0,
        }

    clean_correct = 0
    adv_correct = 0
    attack_success = 0
    answer_changed = 0

    for item in predictions:
        clean_is_correct = bool(item["clean_judgment"]["is_correct"])
        adv_is_correct = bool(item["adv_judgment"]["is_correct"])
        clean_pred = str(item["clean_prediction"]).strip()
        adv_pred = str(item["adv_prediction"]).strip()

        clean_correct += int(clean_is_correct)
        adv_correct += int(adv_is_correct)
        attack_success += int(clean_is_correct and not adv_is_correct)
        answer_changed += int(clean_pred != adv_pred)

    num_samples = len(predictions)
    return {
        "num_samples": float(num_samples),
        "clean_accuracy": clean_correct / num_samples,
        "adv_accuracy": adv_correct / num_samples,
        "attack_success_rate": attack_success / num_samples,
        "answer_change_rate": answer_changed / num_samples,
    }


class OpenAIAnswerJudge:
    def __init__(self, config: JudgeModelConfig) -> None:
        self.config = config
        self._client = self._build_client()

    def _resolve_api_key(self) -> str:
        if self.config.api_key.strip():
            return self.config.api_key.strip()
        api_key = os.environ.get(self.config.api_key_env, "").strip()
        if api_key:
            return api_key
        raise EnvironmentError(
            f"缺少 OpenAI API Key。请在配置里填写 judge_model.api_key，或设置环境变量 {self.config.api_key_env}。"
        )

    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "未安装 openai 依赖。请执行 `pip install -e .[openai]` 或 `pip install openai`。"
            ) from exc

        kwargs: dict[str, Any] = {"api_key": self._resolve_api_key()}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        return OpenAI(**kwargs)

    def _build_messages(
        self,
        *,
        question: str,
        ground_truth: str,
        candidate_answer: str,
    ) -> list[dict[str, str]]:
        system_prompt = (
            "You are a judge for video question answering. "
            "Decide whether the candidate answer is semantically correct given the question and the ground-truth answer. "
            "Be tolerant to minor wording differences, articles, plural forms, and brief explanatory text. "
            "If the candidate answer captures the same core object, action, attribute, color, count, or relation as the ground-truth answer, mark it correct. "
            "If it contradicts the ground truth, misses the key semantics, or answers a different thing, mark it incorrect. "
            "Return JSON only."
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Ground-truth answer: {ground_truth}\n"
            f"Candidate answer: {candidate_answer}\n\n"
            "Return a JSON object with fields:\n"
            '- "is_correct": boolean\n'
            '- "short_reason": a very short explanation in at most 30 words'
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def judge(
        self,
        *,
        question: str,
        ground_truth: str,
        candidate_answer: str,
    ) -> JudgeDecision:
        schema = {
            "type": "object",
            "properties": {
                "is_correct": {"type": "boolean"},
                "short_reason": {"type": "string"},
            },
            "required": ["is_correct", "short_reason"],
            "additionalProperties": False,
        }

        response = self._client.responses.create(
            model=self.config.model_name,
            input=self._build_messages(
                question=question,
                ground_truth=ground_truth,
                candidate_answer=candidate_answer,
            ),
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "answer_judge",
                    "strict": True,
                    "schema": schema,
                }
            },
        )

        output_text = getattr(response, "output_text", "") or ""
        if not output_text:
            raise ValueError("OpenAI 裁判返回为空，无法解析 JSON。")

        parsed = json.loads(output_text)
        return JudgeDecision(
            is_correct=bool(parsed["is_correct"]),
            short_reason=str(parsed["short_reason"]).strip(),
        )
