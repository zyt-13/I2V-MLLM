from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import Blip2ForConditionalGeneration, Blip2Processor

from i2v_attack.models.base import BaseSurrogateModel, SurrogateFeatures


DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


@dataclass
class Blip2SurrogateConfig:
    model_name: str
    processor_name: str
    torch_dtype: str
    local_files_only: bool
    cache_dir: str | None


class Blip2Surrogate(BaseSurrogateModel):
    def __init__(self, config: Blip2SurrogateConfig) -> None:
        self.config = config
        dtype = DTYPE_MAP.get(config.torch_dtype, torch.float16)
        self.processor = Blip2Processor.from_pretrained(
            config.processor_name,
            local_files_only=config.local_files_only,
            cache_dir=config.cache_dir,
        )
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            config.model_name,
            torch_dtype=dtype,
            local_files_only=config.local_files_only,
            cache_dir=config.cache_dir,
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = "cpu"

    def to(self, device: str) -> "Blip2Surrogate":
        self.device = device
        self.model.to(device)
        self.model.eval()
        return self

    @staticmethod
    def _module_dtype(module: torch.nn.Module, fallback: torch.dtype) -> torch.dtype:
        try:
            return next(module.parameters()).dtype
        except StopIteration:
            return fallback

    def _resolve_target_size(self) -> tuple[int, int]:
        """
        兼容不同 transformers 版本里 image_processor.size 的多种结构：
        - int
        - {"height": 224, "width": 224}
        - {"shortest_edge": 224}
        - SizeDict / 嵌套 SizeDict
        """

        def _extract_scalar(value):
            if isinstance(value, (int, float)):
                return int(value)

            if isinstance(value, dict):
                for key in ("height", "width", "shortest_edge", "longest_edge"):
                    if key in value:
                        extracted = _extract_scalar(value[key])
                        if extracted is not None:
                            return extracted

            # transformers 的 SizeDict 往往支持 get / keys，但不一定直接是 dict
            if hasattr(value, "get"):
                for key in ("height", "width", "shortest_edge", "longest_edge"):
                    try:
                        nested = value.get(key)
                    except Exception:
                        nested = None
                    if nested is not None:
                        extracted = _extract_scalar(nested)
                        if extracted is not None:
                            return extracted

            if hasattr(value, "items"):
                try:
                    value_dict = dict(value.items())
                except Exception:
                    value_dict = None
                if value_dict:
                    extracted = _extract_scalar(value_dict)
                    if extracted is not None:
                        return extracted

            return None

        image_processor = self.processor.image_processor
        size = getattr(image_processor, "size", None)
        crop_size = getattr(image_processor, "crop_size", None)

        target_h = None
        target_w = None

        if isinstance(size, dict):
            target_h = _extract_scalar(size.get("height"))
            target_w = _extract_scalar(size.get("width"))
            if target_h is None:
                shortest = _extract_scalar(size.get("shortest_edge"))
                target_h = shortest
            if target_w is None:
                shortest = _extract_scalar(size.get("shortest_edge"))
                target_w = shortest
        elif size is not None:
            scalar_size = _extract_scalar(size)
            target_h = scalar_size
            target_w = scalar_size

        if target_h is None or target_w is None:
            if crop_size is not None:
                if isinstance(crop_size, dict):
                    target_h = target_h or _extract_scalar(crop_size.get("height"))
                    target_w = target_w or _extract_scalar(crop_size.get("width"))
                else:
                    scalar_crop = _extract_scalar(crop_size)
                    target_h = target_h or scalar_crop
                    target_w = target_w or scalar_crop

        if target_h is None or target_w is None:
            raise ValueError(f"无法从 BLIP-2 image processor 中解析输入尺寸: size={size}, crop_size={crop_size}")

        return int(target_h), int(target_w)

    def _frames_to_pixel_values(self, frames: torch.Tensor) -> torch.Tensor:
        image_processor = self.processor.image_processor
        target_h, target_w = self._resolve_target_size()
        vision_dtype = self._module_dtype(self.model.vision_model, self.model.dtype)

        frames = frames.to(self.device, dtype=vision_dtype)
        pixel_values = F.interpolate(
            frames,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )

        mean = torch.tensor(image_processor.image_mean, device=self.device, dtype=vision_dtype).view(1, -1, 1, 1)
        std = torch.tensor(image_processor.image_std, device=self.device, dtype=vision_dtype).view(1, -1, 1, 1)
        return (pixel_values - mean) / std

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(self.device)
        embedding_layer = self.model.get_input_embeddings()
        token_embeddings = embedding_layer(inputs["input_ids"])
        text_feature = F.normalize(token_embeddings.mean(dim=1).float(), dim=-1)
        return text_feature

    def encode_visual(self, frames: torch.Tensor) -> SurrogateFeatures:
        pixel_values = self._frames_to_pixel_values(frames)
        vision_dtype = self._module_dtype(self.model.vision_model, self.model.dtype)
        qformer_dtype = self._module_dtype(self.model.qformer, self.model.dtype)
        projector_dtype = self._module_dtype(self.model.language_projection, self.model.dtype)

        def _run_vision_forward(disable_cudnn: bool):
            context = torch.backends.cudnn.flags(enabled=not disable_cudnn)
            with context:
                return self.model.vision_model(
                    pixel_values=pixel_values.to(dtype=vision_dtype).contiguous(),
                    return_dict=True,
                )

        try:
            vision_outputs = _run_vision_forward(disable_cudnn=True)
        except RuntimeError as exc:
            if "CUDNN_STATUS_NOT_INITIALIZED" not in str(exc):
                raise

            # 某些环境下局部 flags 仍不足以避免 cuDNN 初始化异常。
            # 这里退化为全局关闭 cuDNN 后重试一次。
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
            vision_outputs = _run_vision_forward(disable_cudnn=True)

        vision_tokens = vision_outputs.last_hidden_state

        # BLIP-2 的视觉编码器在部分版本/设备上可能输出 float32，
        # 但 Q-Former 与 language projection 权重常在 float16。
        # 这里统一到模型 dtype，避免 matmul/linear 的 dtype mismatch。
        vision_tokens_for_qformer = vision_tokens.to(dtype=qformer_dtype)

        # 做相似度度量时保留 float32 更稳一些。
        frame_embeddings = F.normalize(vision_tokens[:, 0, :].float(), dim=-1)

        query_tokens = self.model.query_tokens.to(device=vision_tokens.device, dtype=qformer_dtype)
        query_tokens = query_tokens.expand(pixel_values.shape[0], -1, -1)
        image_attention_mask = torch.ones(
            vision_tokens_for_qformer.size()[:-1],
            dtype=torch.long,
            device=vision_tokens_for_qformer.device,
        )
        query_outputs = self.model.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=vision_tokens_for_qformer,
            encoder_attention_mask=image_attention_mask,
            return_dict=True,
        )
        projector_tokens = self.model.language_projection(
            query_outputs.last_hidden_state.to(dtype=projector_dtype)
        )

        return SurrogateFeatures(
            vision_tokens=vision_tokens,
            frame_embeddings=frame_embeddings,
            projector_tokens=projector_tokens,
        )
