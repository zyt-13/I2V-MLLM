from __future__ import annotations

import json
import os
import time
from typing import Any

from i2v_attack.config import JudgeModelConfig
from i2v_attack.evaluation.openai_judge import JudgeDecision


class DeepSeekAnswerJudge:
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
            f"缺少 DeepSeek API Key。请在配置里填写 judge_model.api_key，或设置环境变量 {self.config.api_key_env}。"
        )

    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "未安装 openai 依赖。请执行 `pip install -e .[openai]` 或 `pip install openai`。"
            ) from exc

        base_url = self.config.base_url or "https://api.deepseek.com"
        return OpenAI(api_key=self._resolve_api_key(), base_url=base_url)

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
            "Return only a JSON object."
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Ground-truth answer: {ground_truth}\n"
            f"Candidate answer: {candidate_answer}\n\n"
            "Return a JSON object with fields:\n"
            '- "is_correct": boolean\n'
            '- "short_reason": a very short explanation in at most 30 words\n'
            "Do not output any extra text."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _extract_json_text(self, content: str) -> str:
        content = content.strip()
        if content.startswith("{") and content.endswith("}"):
            return content

        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return content[start : end + 1]
        raise ValueError(f"DeepSeek 裁判未返回合法 JSON: {content}")

    def _extract_message_text(self, response: Any) -> str:
        choice = response.choices[0]
        message = choice.message

        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content

        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and item.get("text"):
                        text_parts.append(str(item["text"]))
                else:
                    text = getattr(item, "text", None)
                    if text:
                        text_parts.append(str(text))
            if text_parts:
                return "\n".join(text_parts)

        tool_calls = getattr(message, "tool_calls", None) or []
        for tool_call in tool_calls:
            function_obj = getattr(tool_call, "function", None)
            if function_obj is None:
                continue
            arguments = getattr(function_obj, "arguments", None)
            if isinstance(arguments, str) and arguments.strip():
                return arguments

        # 某些兼容实现会把原始内容放在完整对象的 dict 里。
        try:
            raw_dict = response.model_dump()
        except Exception:
            raw_dict = None

        if isinstance(raw_dict, dict):
            try:
                raw_message = raw_dict["choices"][0]["message"]
                raw_content = raw_message.get("content")
                if isinstance(raw_content, str) and raw_content.strip():
                    return raw_content
                if isinstance(raw_content, list):
                    text_parts = []
                    for item in raw_content:
                        if isinstance(item, dict) and item.get("text"):
                            text_parts.append(str(item["text"]))
                    if text_parts:
                        return "\n".join(text_parts)
            except Exception:
                pass

        return ""

    def _request_once(
        self,
        *,
        question: str,
        ground_truth: str,
        candidate_answer: str,
    ) -> str:
        response = self._client.chat.completions.create(
            model=self.config.model_name,
            messages=self._build_messages(
                question=question,
                ground_truth=ground_truth,
                candidate_answer=candidate_answer,
            ),
            temperature=self.config.temperature,
            max_tokens=self.config.max_output_tokens,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        return self._extract_message_text(response)

    def judge(
        self,
        *,
        question: str,
        ground_truth: str,
        candidate_answer: str,
    ) -> JudgeDecision:
        last_error = ""
        for attempt in range(3):
            content = self._request_once(
                question=question,
                ground_truth=ground_truth,
                candidate_answer=candidate_answer,
            )
            if content.strip():
                parsed = json.loads(self._extract_json_text(content))
                return JudgeDecision(
                    is_correct=bool(parsed["is_correct"]),
                    short_reason=str(parsed["short_reason"]).strip(),
                )

            last_error = "DeepSeek 返回空 content"
            if attempt < 2:
                time.sleep(1.0)

        raise ValueError(f"DeepSeek 裁判未返回合法 JSON: {last_error}")
