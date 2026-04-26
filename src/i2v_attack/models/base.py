from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class SurrogateFeatures:
    vision_tokens: torch.Tensor
    frame_embeddings: torch.Tensor
    projector_tokens: torch.Tensor


class BaseSurrogateModel(ABC):
    @abstractmethod
    def to(self, device: str) -> "BaseSurrogateModel":
        """把模型移动到指定设备。"""

    @abstractmethod
    def encode_visual(self, frames: torch.Tensor) -> SurrogateFeatures:
        """提取视觉层特征和投影层特征。"""

    @abstractmethod
    def encode_text(self, text: str) -> torch.Tensor:
        """把文本编码为与投影空间可比较的向量。"""

