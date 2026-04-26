from __future__ import annotations

import os
from pathlib import Path

from i2v_attack.config import RuntimeConfig


def apply_runtime_env(runtime: RuntimeConfig) -> None:
    if runtime.hf_hub_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if runtime.transformers_offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if runtime.hf_datasets_offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    if runtime.hf_cache_dir:
        cache_dir = str(Path(runtime.hf_cache_dir).expanduser())
        os.environ["HF_HUB_CACHE"] = cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir


def apply_cuda_visible_devices(gpu_id: int | None) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
