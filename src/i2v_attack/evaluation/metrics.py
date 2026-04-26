from __future__ import annotations

from typing import Any


def summarize_attack_results(result_json: dict[str, Any]) -> dict[str, float]:
    """
    汇总攻击过程中的中间指标，便于快速检查是否生效。
    """
    if not result_json["results"]:
        return {
            "num_samples": 0.0,
            "avg_total_loss": 0.0,
            "avg_intra_frame_loss": 0.0,
            "avg_inter_frame_loss": 0.0,
            "avg_projector_feature_loss": 0.0,
        }

    num_samples = len(result_json["results"])
    total_loss = 0.0
    intra_loss = 0.0
    inter_loss = 0.0
    projector_loss = 0.0

    for item in result_json["results"]:
        metrics = item["attack_metrics"]
        total_loss += metrics["total_loss"]
        intra_loss += metrics["intra_frame_loss"]
        inter_loss += metrics["inter_frame_loss"]
        projector_loss += metrics["projector_feature_loss"]

    return {
        "num_samples": float(num_samples),
        "avg_total_loss": total_loss / num_samples,
        "avg_intra_frame_loss": intra_loss / num_samples,
        "avg_inter_frame_loss": inter_loss / num_samples,
        "avg_projector_feature_loss": projector_loss / num_samples,
    }

