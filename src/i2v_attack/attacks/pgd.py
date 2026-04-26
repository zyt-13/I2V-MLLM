from __future__ import annotations

import torch


def init_delta_like(
    x: torch.Tensor,
    epsilon: float,
    random_start: bool,
    clip_min: float,
    clip_max: float,
) -> torch.Tensor:
    if random_start:
        delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
    else:
        delta = torch.zeros_like(x)
    delta = torch.clamp(x + delta, clip_min, clip_max) - x
    return delta.detach()


def pgd_project(delta: torch.Tensor, epsilon: float) -> torch.Tensor:
    return delta.clamp(-epsilon, epsilon)

