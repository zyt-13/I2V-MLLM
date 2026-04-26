from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1)


def intra_frame_loss(clean_frame_embeddings: torch.Tensor, adv_frame_embeddings: torch.Tensor) -> torch.Tensor:
    """
    对应论文里的空间维破坏项。
    """
    return cosine_distance(clean_frame_embeddings, adv_frame_embeddings).mean()


def inter_frame_loss(clean_frame_embeddings: torch.Tensor, adv_frame_embeddings: torch.Tensor) -> torch.Tensor:
    """
    对应论文里的时间维破坏项。
    用相似度矩阵的差异来刻画时序关系被扰乱的程度。
    """
    clean_sim = clean_frame_embeddings @ clean_frame_embeddings.transpose(0, 1)
    adv_sim = adv_frame_embeddings @ adv_frame_embeddings.transpose(0, 1)
    return F.mse_loss(adv_sim, clean_sim, reduction="mean")


def projector_feature_loss(clean_projector_tokens: torch.Tensor, adv_projector_tokens: torch.Tensor) -> torch.Tensor:
    """
    拉开投影层输出，近似论文里的 projector attack 第一项。
    """
    clean_flat = clean_projector_tokens.mean(dim=1)
    adv_flat = adv_projector_tokens.mean(dim=1)
    return cosine_distance(clean_flat, adv_flat).mean()


def cross_modal_loss(adv_projector_tokens: torch.Tensor, text_embedding: torch.Tensor) -> torch.Tensor:
    """
    降低对抗视觉特征与文本语义的一致性。
    """
    adv_flat = F.normalize(adv_projector_tokens.mean(dim=1), dim=-1)
    text_embedding = F.normalize(text_embedding, dim=-1)
    similarity = (adv_flat * text_embedding).sum(dim=-1)
    return similarity.mean()

