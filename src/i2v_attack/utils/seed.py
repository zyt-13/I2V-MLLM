from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int, disable_cudnn: bool = True) -> None:
    """统一设置随机种子，并可选全局关闭 cuDNN。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if disable_cudnn:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
