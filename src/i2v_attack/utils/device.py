from __future__ import annotations

import torch


def resolve_device(requested_device: str) -> str:
    """
    优先尊重配置文件，但如果用户没有可用 GPU，就自动回退到 CPU。
    """
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested_device

