from __future__ import annotations

import traceback
from pathlib import Path

import torch
from tqdm import tqdm

from i2v_attack.attacks.i2v_mllm import I2VMLLMAttack
from i2v_attack.captioners.openai_captioner import OpenAICaptioner
from i2v_attack.captioners.rule_based import RuleBasedCaptioner
from i2v_attack.config import AppConfig
from i2v_attack.data.manifest import SampleRecord
from i2v_attack.data.sampling import propagate_perturbation_to_video, split_video_to_keyframes
from i2v_attack.data.video_io import load_video_frames, save_video_frames
from i2v_attack.models.factory import build_surrogate
from i2v_attack.utils.device import resolve_device
from i2v_attack.utils.io import ensure_dir, write_json


def _build_captioner(config: AppConfig):
    if config.captioner.type == "rule":
        return RuleBasedCaptioner()
    if config.captioner.type == "openai":
        return OpenAICaptioner(
            model_name=config.captioner.openai_model,
            temperature=config.captioner.temperature,
        )
    raise ValueError(f"不支持的 captioner 类型: {config.captioner.type}")


def run_attack_pipeline(
    config: AppConfig,
    samples: list[SampleRecord],
    output_dir: str | Path,
) -> dict:
    output_root = ensure_dir(output_dir)
    device = resolve_device(config.device)
    surrogate = build_surrogate(config.surrogate).to(device)
    attack = I2VMLLMAttack(surrogate=surrogate, config=config.attack)
    captioner = _build_captioner(config)

    results: list[dict] = []
    skipped: list[dict] = []

    for sample in tqdm(samples, desc="Generating adversarial videos"):
        try:
            if not sample.video_path:
                raise FileNotFoundError("sample.video_path 为空")

            clean_frames = load_video_frames(
                video_path=sample.video_path,
                num_frames=config.data.num_frames,
                image_size=config.data.image_size,
            ).to(device)

            caption_text = sample.caption_text or captioner.build_caption(sample.question, sample.answer)
            keyframe_batch = split_video_to_keyframes(clean_frames, config.data.keyframe_ratio)
            artifacts = attack.run(keyframe_batch.keyframes, caption_text=caption_text)
            adv_video = propagate_perturbation_to_video(
                clean_frames=clean_frames,
                adv_keyframes=artifacts.adv_keyframes,
                keyframe_batch=keyframe_batch,
                clip_min=config.attack.clip_min,
                clip_max=config.attack.clip_max,
            )

            sample_output_dir = ensure_dir(output_root / sample.sample_id)
            adv_video_path = sample_output_dir / "adv.mp4"
            clean_video_path = sample_output_dir / "clean.mp4"
            metadata_path = sample_output_dir / "metadata.json"

            if config.output.save_adv_video:
                save_video_frames(adv_video, adv_video_path, fps=config.data.fps)
            if config.output.save_clean_copy:
                save_video_frames(clean_frames, clean_video_path, fps=config.data.fps)

            sample_result = {
                "sample_id": sample.sample_id,
                "video_path": sample.video_path,
                "question": sample.question,
                "answer": sample.answer,
                "caption_text": caption_text,
                "adv_video_path": str(adv_video_path) if config.output.save_adv_video else None,
                "clean_video_path": str(clean_video_path) if config.output.save_clean_copy else None,
                "keyframe_indices": keyframe_batch.keyframe_indices,
                "clip_ranges": keyframe_batch.clip_ranges,
                "attack_metrics": artifacts.metrics,
                "loss_trace": artifacts.loss_trace,
            }
            if config.output.save_metadata:
                write_json(sample_result, metadata_path)

            results.append(sample_result)
        except Exception as exc:
            skipped.append(
                {
                    "sample_id": sample.sample_id,
                    "video_path": sample.video_path,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )

    final_result = {
        "num_samples": len(results),
        "num_skipped": len(skipped),
        "results": results,
        "skipped": skipped,
    }
    write_json(final_result, output_root / "results.json")
    return final_result
