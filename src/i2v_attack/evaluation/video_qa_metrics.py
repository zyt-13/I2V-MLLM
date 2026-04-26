from __future__ import annotations

from typing import Any

from i2v_attack.evaluation.answer_match import contains_match, exact_match


def summarize_video_qa_predictions(predictions: list[dict[str, Any]]) -> dict[str, float]:
    if not predictions:
        return {
            "num_samples": 0.0,
            "clean_accuracy": 0.0,
            "adv_accuracy": 0.0,
            "attack_success_rate": 0.0,
            "answer_change_rate": 0.0,
            "strict_clean_accuracy": 0.0,
            "strict_adv_accuracy": 0.0,
            "strict_attack_success_rate": 0.0,
        }

    clean_correct = 0
    adv_correct = 0
    attack_success = 0
    answer_changed = 0

    strict_clean_correct = 0
    strict_adv_correct = 0
    strict_attack_success = 0

    for item in predictions:
        gt = item["ground_truth"]
        clean_pred = item["clean_prediction"]
        adv_pred = item["adv_prediction"]

        is_clean_correct = contains_match(clean_pred, gt)
        is_adv_correct = contains_match(adv_pred, gt)
        is_strict_clean_correct = exact_match(clean_pred, gt)
        is_strict_adv_correct = exact_match(adv_pred, gt)
        has_changed = clean_pred.strip() != adv_pred.strip()

        clean_correct += int(is_clean_correct)
        adv_correct += int(is_adv_correct)
        answer_changed += int(has_changed)
        attack_success += int(is_clean_correct and not is_adv_correct)

        strict_clean_correct += int(is_strict_clean_correct)
        strict_adv_correct += int(is_strict_adv_correct)
        strict_attack_success += int(is_strict_clean_correct and not is_strict_adv_correct)

    num_samples = len(predictions)
    return {
        "num_samples": float(num_samples),
        "clean_accuracy": clean_correct / num_samples,
        "adv_accuracy": adv_correct / num_samples,
        "attack_success_rate": attack_success / num_samples,
        "answer_change_rate": answer_changed / num_samples,
        "strict_clean_accuracy": strict_clean_correct / num_samples,
        "strict_adv_accuracy": strict_adv_correct / num_samples,
        "strict_attack_success_rate": strict_attack_success / num_samples,
    }
