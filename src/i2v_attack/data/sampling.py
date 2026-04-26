from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class KeyframeBatch:
    keyframes: torch.Tensor
    keyframe_indices: list[int]
    clip_ranges: list[tuple[int, int]]


def split_video_to_keyframes(frames: torch.Tensor, keyframe_ratio: float) -> KeyframeBatch:
    """
    按论文思路把视频均匀切成多个 clip，并选每个 clip 的首帧作为关键帧。

    参数:
        frames: [T, C, H, W]
        keyframe_ratio: 关键帧占总帧数的比例，例如 0.25 表示每 4 帧取 1 帧。
    """
    total_frames = frames.shape[0]
    clip_stride = max(1, round(1.0 / keyframe_ratio))

    keyframe_indices: list[int] = []
    clip_ranges: list[tuple[int, int]] = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + clip_stride)
        keyframe_indices.append(start)
        clip_ranges.append((start, end))
        start = end

    keyframes = frames[keyframe_indices]
    return KeyframeBatch(
        keyframes=keyframes,
        keyframe_indices=keyframe_indices,
        clip_ranges=clip_ranges,
    )


def propagate_perturbation_to_video(
    clean_frames: torch.Tensor,
    adv_keyframes: torch.Tensor,
    keyframe_batch: KeyframeBatch,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> torch.Tensor:
    """
    把关键帧学到的扰动复制给对应 clip 的所有帧。
    """
    adv_video = clean_frames.clone()
    clean_keyframes = clean_frames[keyframe_batch.keyframe_indices]
    delta = adv_keyframes - clean_keyframes

    for delta_idx, (start, end) in enumerate(keyframe_batch.clip_ranges):
        adv_video[start:end] = torch.clamp(clean_frames[start:end] + delta[delta_idx], clip_min, clip_max)
    return adv_video

