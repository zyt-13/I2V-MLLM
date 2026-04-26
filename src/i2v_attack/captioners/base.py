from __future__ import annotations

from abc import ABC, abstractmethod


class BaseCaptioner(ABC):
    @abstractmethod
    def build_caption(self, question: str, answer: str) -> str:
        """把 QA 对转换成简洁的描述句子。"""

