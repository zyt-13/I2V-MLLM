from __future__ import annotations

from i2v_attack.config import SurrogateConfig
from i2v_attack.models.base import BaseSurrogateModel
from i2v_attack.models.blip2_surrogate import Blip2Surrogate, Blip2SurrogateConfig


def build_surrogate(config: SurrogateConfig) -> BaseSurrogateModel:
    if config.type == "blip2":
        return Blip2Surrogate(
            Blip2SurrogateConfig(
                model_name=config.model_name,
                processor_name=config.processor_name,
                torch_dtype=config.torch_dtype,
                local_files_only=config.local_files_only,
                cache_dir=config.cache_dir,
            )
        )
    raise ValueError(f"不支持的代理模型类型: {config.type}")
