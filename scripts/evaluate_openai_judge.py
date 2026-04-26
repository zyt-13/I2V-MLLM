from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2v_attack.config import load_app_config
from i2v_attack.evaluation.judge_factory import build_answer_judge
from i2v_attack.evaluation.openai_judge import summarize_judged_predictions
from i2v_attack.utils.io import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 GPT-4o-mini 等 OpenAI 模型作为裁判评测问答结果")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument(
        "--prediction-json",
        type=str,
        required=True,
        help="目标模型问答输出文件路径，例如 videollama_eval_v5.json",
    )
    parser.add_argument("--output-json", type=str, required=True, help="裁判评测结果输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    judge = build_answer_judge(config.judge_model)

    with Path(args.prediction_json).open("r", encoding="utf-8") as handle:
        prediction_json = json.load(handle)

    predictions: list[dict] = []
    skipped: list[dict] = []
    items = prediction_json.get("predictions", [])
    total = len(items)
    output_path = Path(args.output_json)

    for index, item in enumerate(items, start=1):
        sample_id = item["sample_id"]
        question = item["question"]
        ground_truth = item["ground_truth"]
        clean_prediction = item["clean_prediction"]
        adv_prediction = item["adv_prediction"]

        try:
            print(f"[{index}/{total}] judge clean sample_id={sample_id}", flush=True)
            clean_judgment = judge.judge(
                question=question,
                ground_truth=ground_truth,
                candidate_answer=clean_prediction,
            )

            print(f"[{index}/{total}] judge adv   sample_id={sample_id}", flush=True)
            adv_judgment = judge.judge(
                question=question,
                ground_truth=ground_truth,
                candidate_answer=adv_prediction,
            )

            predictions.append(
                {
                    "sample_id": sample_id,
                    "question": question,
                    "ground_truth": ground_truth,
                    "clean_prediction": clean_prediction,
                    "adv_prediction": adv_prediction,
                    "clean_judgment": {
                        "is_correct": clean_judgment.is_correct,
                        "short_reason": clean_judgment.short_reason,
                    },
                    "adv_judgment": {
                        "is_correct": adv_judgment.is_correct,
                        "short_reason": adv_judgment.short_reason,
                    },
                }
            )
        except Exception as exc:
            skipped.append(
                {
                    "sample_id": sample_id,
                    "error": str(exc),
                    "question": question,
                    "ground_truth": ground_truth,
                }
            )
            print(f"[{index}/{total}] skipped sample_id={sample_id}: {exc}", flush=True)

        summary = summarize_judged_predictions(predictions)
        output = {
            "summary": summary,
            "judge_model": config.judge_model.model_name,
            "num_skipped": len(skipped),
            "predictions": predictions,
            "skipped": skipped,
        }
        write_json(output, output_path)

    print(json.dumps(summarize_judged_predictions(predictions), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
