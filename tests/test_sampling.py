from __future__ import annotations

import torch

from i2v_attack.data.sampling import propagate_perturbation_to_video, split_video_to_keyframes


def test_split_video_to_keyframes():
    frames = torch.rand(8, 3, 4, 4)
    batch = split_video_to_keyframes(frames, keyframe_ratio=0.25)
    assert batch.keyframe_indices == [0, 4]
    assert batch.clip_ranges == [(0, 4), (4, 8)]


def test_propagate_perturbation_to_video():
    frames = torch.zeros(8, 3, 2, 2)
    batch = split_video_to_keyframes(frames, keyframe_ratio=0.25)
    adv_keyframes = torch.ones_like(batch.keyframes) * 0.1
    adv_video = propagate_perturbation_to_video(frames, adv_keyframes, batch)
    assert torch.allclose(adv_video[:4], torch.full_like(adv_video[:4], 0.1))
    assert torch.allclose(adv_video[4:], torch.full_like(adv_video[4:], 0.1))
