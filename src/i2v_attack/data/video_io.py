from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image


def _require_decord():
    try:
        from decord import VideoReader, cpu
    except ImportError as exc:
        raise ImportError("请先安装 decord：pip install decord") from exc
    return VideoReader, cpu


def load_video_frames(
    video_path: str | Path,
    num_frames: int,
    image_size: int,
) -> torch.Tensor:
    """
    从视频中均匀采样固定数量帧，并转换为 [T, C, H, W]、取值范围 [0, 1] 的张量。
    """
    VideoReader, cpu = _require_decord()
    reader = VideoReader(str(video_path), ctx=cpu(0))
    total_frames = len(reader)
    indices = np.linspace(0, max(total_frames - 1, 0), num=num_frames, dtype=np.int64)
    batch = reader.get_batch(indices).asnumpy()

    frames = []
    for frame in batch:
        image = Image.fromarray(frame).convert("RGB").resize((image_size, image_size))
        array = np.asarray(image, dtype=np.float32) / 255.0
        frames.append(torch.from_numpy(array).permute(2, 0, 1))
    return torch.stack(frames, dim=0)


def save_video_frames(frames: torch.Tensor, output_path: str | Path, fps: int) -> None:
    """
    把 [T, C, H, W] 格式张量写回 MP4 视频。
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    array = (
        frames.detach()
        .cpu()
        .clamp(0.0, 1.0)
        .permute(0, 2, 3, 1)
        .mul(255.0)
        .byte()
        .numpy()
    )
    imageio.mimwrite(path, list(array), fps=fps, codec="libx264")

