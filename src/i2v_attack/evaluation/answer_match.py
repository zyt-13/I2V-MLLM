from __future__ import annotations

import re
import string


def normalize_answer(text: str) -> str:
    text = text.strip().lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def contains_match(prediction: str, ground_truth: str) -> bool:
    pred = normalize_answer(prediction)
    gt = normalize_answer(ground_truth)

    if not pred or not gt:
        return False
    if pred == gt:
        return True

    pred_tokens = pred.split()
    gt_tokens = gt.split()

    # 单词级答案最常见，允许它作为完整词出现在生成式回答里。
    if len(gt_tokens) == 1 and gt in pred_tokens:
        return True

    # 多词短答案允许作为连续片段出现在回答中。
    if f" {gt} " in f" {pred} ":
        return True

    # 某些模型会给出更短的同义性截断回答，例如 ground truth 为 "toy gun"
    # 而模型只答 "gun"。这里保守地只在 ground truth 本身较短时允许双向包含。
    if len(gt_tokens) <= 3 and len(pred_tokens) <= 3:
        if gt in pred or pred in gt:
            return True

    return False
