from __future__ import annotations

from dataclasses import dataclass

import torch

from i2v_attack.attacks.losses import (
    cross_modal_loss,
    inter_frame_loss,
    intra_frame_loss,
    projector_feature_loss,
)
from i2v_attack.attacks.pgd import init_delta_like, pgd_project
from i2v_attack.config import AttackConfig
from i2v_attack.models.base import BaseSurrogateModel


@dataclass
class AttackArtifacts:
    adv_keyframes: torch.Tensor
    loss_trace: list[float]
    metrics: dict[str, float]


class I2VMLLMAttack:
    """
    论文方法的工程化实现：
    在关键帧上联合优化视觉层损失和投影层损失，然后把扰动传播回整段视频。
    """

    def __init__(self, surrogate: BaseSurrogateModel, config: AttackConfig) -> None:
        self.surrogate = surrogate
        self.config = config

    def run(self, keyframes: torch.Tensor, caption_text: str) -> AttackArtifacts:
        device = keyframes.device
        clean_keyframes = keyframes.detach()

        with torch.no_grad():
            clean_features = self.surrogate.encode_visual(clean_keyframes)
            text_embedding = self.surrogate.encode_text(caption_text)

        delta = init_delta_like(
            clean_keyframes,
            epsilon=self.config.epsilon,
            random_start=self.config.random_start,
            clip_min=self.config.clip_min,
            clip_max=self.config.clip_max,
        ).to(device)

        loss_trace: list[float] = []
        last_metrics: dict[str, float] = {}

        for _ in range(self.config.num_steps):
            delta.requires_grad_(True)
            adv_keyframes = torch.clamp(
                clean_keyframes + delta,
                self.config.clip_min,
                self.config.clip_max,
            )
            adv_features = self.surrogate.encode_visual(adv_keyframes)

            loss_intra = intra_frame_loss(clean_features.frame_embeddings, adv_features.frame_embeddings)
            loss_inter = inter_frame_loss(clean_features.frame_embeddings, adv_features.frame_embeddings)
            loss_projector = projector_feature_loss(clean_features.projector_tokens, adv_features.projector_tokens)
            loss_cross_modal = cross_modal_loss(adv_features.projector_tokens, text_embedding)

            total_loss = (
                self.config.weights.intra_frame * loss_intra
                + self.config.weights.inter_frame * loss_inter
                + self.config.weights.projector_feature * loss_projector
                - self.config.weights.cross_modal * loss_cross_modal
            )
            loss_trace.append(float(total_loss.detach().cpu()))

            grad = torch.autograd.grad(total_loss, delta, retain_graph=False, create_graph=False)[0]
            delta = delta.detach() + self.config.step_size * grad.sign()
            delta = pgd_project(delta, self.config.epsilon)
            delta = torch.clamp(clean_keyframes + delta, self.config.clip_min, self.config.clip_max) - clean_keyframes

            last_metrics = {
                "total_loss": float(total_loss.detach().cpu()),
                "intra_frame_loss": float(loss_intra.detach().cpu()),
                "inter_frame_loss": float(loss_inter.detach().cpu()),
                "projector_feature_loss": float(loss_projector.detach().cpu()),
                "cross_modal_similarity": float(loss_cross_modal.detach().cpu()),
            }

        adv_keyframes = torch.clamp(
            clean_keyframes + delta.detach(),
            self.config.clip_min,
            self.config.clip_max,
        )
        return AttackArtifacts(
            adv_keyframes=adv_keyframes,
            loss_trace=loss_trace,
            metrics=last_metrics,
        )

