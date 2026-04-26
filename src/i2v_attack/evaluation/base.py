from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class VideoQAPrediction:
    sample_id: str
    question: str
    ground_truth: str
    clean_prediction: str
    adv_prediction: str


class BaseVideoQAModel(ABC):
    @abstractmethod
    def answer(self, video_path: str, question: str) -> str:
        """对单个视频问答样本生成答案。"""

    def close(self) -> None:
        """可选清理钩子，供常驻评测模型释放资源。"""
        return None
