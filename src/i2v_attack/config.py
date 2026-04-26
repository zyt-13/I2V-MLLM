from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    image_size: int
    num_frames: int
    fps: int
    keyframe_ratio: float


@dataclass
class DatasetConfig:
    name: str
    split: str
    video_root: str
    annotation_dir: str
    train_annotation: str
    val_annotation: str
    test_annotation: str
    mapping_file: str


@dataclass
class CaptionerConfig:
    type: str
    openai_model: str
    temperature: float


@dataclass
class RuntimeConfig:
    local_files_only: bool
    hf_hub_offline: bool
    transformers_offline: bool
    hf_datasets_offline: bool
    hf_cache_dir: str


@dataclass
class ServerConfig:
    username: str
    project_root: str
    conda_env: str
    gpu_type: str
    default_gpu: int
    available_gpus: list[int]


@dataclass
class SurrogateConfig:
    type: str
    model_name: str
    processor_name: str
    torch_dtype: str
    local_files_only: bool
    cache_dir: str | None


@dataclass
class TargetModelConfig:
    type: str
    weights_path: str
    repo_root: str
    inference_script: str
    cfg_path: str
    llama_model_path: str
    python_bin: str
    model_type: str
    gpu_id: int
    num_beams: int
    temperature: float
    prompt_template: str
    max_new_tokens: int


@dataclass
class EvaluationConfig:
    enabled: bool
    batch_size: int
    metrics: list[str]


@dataclass
class JudgeModelConfig:
    type: str
    model_name: str
    api_key: str
    api_key_env: str
    base_url: str
    temperature: float
    max_output_tokens: int


@dataclass
class AttackWeightConfig:
    intra_frame: float
    inter_frame: float
    projector_feature: float
    cross_modal: float


@dataclass
class AttackConfig:
    epsilon: float
    step_size: float
    num_steps: int
    random_start: bool
    clip_min: float
    clip_max: float
    weights: AttackWeightConfig


@dataclass
class OutputConfig:
    save_clean_copy: bool
    save_metadata: bool
    save_adv_video: bool


@dataclass
class AppConfig:
    seed: int
    device: str
    dtype: str
    runtime: RuntimeConfig
    server: ServerConfig
    data: DataConfig
    dataset: DatasetConfig
    captioner: CaptionerConfig
    surrogate: SurrogateConfig
    target_model: TargetModelConfig
    evaluation: EvaluationConfig
    judge_model: JudgeModelConfig
    attack: AttackConfig
    output: OutputConfig


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _expand_user_path(path: str | None) -> str | None:
    if not path:
        return path
    return str(Path(path).expanduser())


def load_app_config(path: str | Path) -> AppConfig:
    raw = _read_yaml(path)
    runtime_raw = raw.get("runtime", {})
    server_raw = raw.get("server", {})
    dataset_raw = raw.get("dataset", {})
    surrogate_raw = raw["surrogate"]
    target_model_raw = raw.get("target_model", {})
    evaluation_raw = raw.get("evaluation", {})
    judge_model_raw = raw.get("judge_model", {})

    return AppConfig(
        seed=raw["seed"],
        device=raw["device"],
        dtype=raw["dtype"],
        runtime=RuntimeConfig(
            local_files_only=runtime_raw.get("local_files_only", False),
            hf_hub_offline=runtime_raw.get("hf_hub_offline", False),
            transformers_offline=runtime_raw.get("transformers_offline", False),
            hf_datasets_offline=runtime_raw.get("hf_datasets_offline", False),
            hf_cache_dir=_expand_user_path(runtime_raw.get("hf_cache_dir", "")) or "",
        ),
        server=ServerConfig(
            username=server_raw.get("username", ""),
            project_root=server_raw.get("project_root", ""),
            conda_env=server_raw.get("conda_env", ""),
            gpu_type=server_raw.get("gpu_type", ""),
            default_gpu=server_raw.get("default_gpu", 0),
            available_gpus=server_raw.get("available_gpus", [0]),
        ),
        data=DataConfig(**raw["data"]),
        dataset=DatasetConfig(
            name=dataset_raw.get("name", ""),
            split=dataset_raw.get("split", ""),
            video_root=dataset_raw.get("video_root", ""),
            annotation_dir=dataset_raw.get("annotation_dir", ""),
            train_annotation=dataset_raw.get("train_annotation", ""),
            val_annotation=dataset_raw.get("val_annotation", ""),
            test_annotation=dataset_raw.get("test_annotation", ""),
            mapping_file=dataset_raw.get("mapping_file", ""),
        ),
        captioner=CaptionerConfig(**raw["captioner"]),
        surrogate=SurrogateConfig(
            type=surrogate_raw["type"],
            model_name=surrogate_raw["model_name"],
            processor_name=surrogate_raw["processor_name"],
            torch_dtype=surrogate_raw["torch_dtype"],
            local_files_only=surrogate_raw.get("local_files_only", runtime_raw.get("local_files_only", False)),
            cache_dir=_expand_user_path(surrogate_raw.get("cache_dir", runtime_raw.get("hf_cache_dir"))),
        ),
        target_model=TargetModelConfig(
            type=target_model_raw.get("type", "videollama"),
            weights_path=_expand_user_path(target_model_raw.get("weights_path", "")) or "",
            repo_root=_expand_user_path(target_model_raw.get("repo_root", "")) or "",
            inference_script=_expand_user_path(target_model_raw.get("inference_script", "")) or "",
            cfg_path=_expand_user_path(target_model_raw.get("cfg_path", "")) or "",
            llama_model_path=_expand_user_path(target_model_raw.get("llama_model_path", "")) or "",
            python_bin=target_model_raw.get("python_bin", "python"),
            model_type=target_model_raw.get("model_type", "vicuna"),
            gpu_id=target_model_raw.get("gpu_id", server_raw.get("default_gpu", 0)),
            num_beams=target_model_raw.get("num_beams", 1),
            temperature=target_model_raw.get("temperature", 1.0),
            prompt_template=target_model_raw.get("prompt_template", "{question}"),
            max_new_tokens=target_model_raw.get("max_new_tokens", 32),
        ),
        evaluation=EvaluationConfig(
            enabled=evaluation_raw.get("enabled", False),
            batch_size=evaluation_raw.get("batch_size", 1),
            metrics=evaluation_raw.get(
                "metrics",
                ["clean_accuracy", "adv_accuracy", "attack_success_rate", "answer_change_rate"],
            ),
        ),
        judge_model=JudgeModelConfig(
            type=judge_model_raw.get("type", "openai"),
            model_name=judge_model_raw.get("model_name", "gpt-4o-mini"),
            api_key=judge_model_raw.get("api_key", ""),
            api_key_env=judge_model_raw.get("api_key_env", "OPENAI_API_KEY"),
            base_url=judge_model_raw.get("base_url", ""),
            temperature=judge_model_raw.get("temperature", 0.0),
            max_output_tokens=judge_model_raw.get("max_output_tokens", 128),
        ),
        attack=AttackConfig(
            epsilon=raw["attack"]["epsilon"],
            step_size=raw["attack"]["step_size"],
            num_steps=raw["attack"]["num_steps"],
            random_start=raw["attack"]["random_start"],
            clip_min=raw["attack"]["clip_min"],
            clip_max=raw["attack"]["clip_max"],
            weights=AttackWeightConfig(**raw["attack"]["weights"]),
        ),
        output=OutputConfig(**raw["output"]),
    )
