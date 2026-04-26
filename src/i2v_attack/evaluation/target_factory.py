from __future__ import annotations

from i2v_attack.config import TargetModelConfig
from i2v_attack.evaluation.base import BaseVideoQAModel
from i2v_attack.evaluation.videollama_target import VideoLLaMATargetModel


def build_target_model(config: TargetModelConfig) -> BaseVideoQAModel:
    if config.type == "videollama":
        return VideoLLaMATargetModel(config)
    raise ValueError(f"不支持的目标评测模型类型: {config.type}")
