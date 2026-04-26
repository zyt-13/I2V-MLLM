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
from i2v_attack.evaluation.target_factory import build_target_model
from i2v_attack.evaluation.video_qa_metrics import summarize_video_qa_predictions
from i2v_attack.utils.io import write_json
from i2v_attack.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 Video-LLaMA 评测 clean/adv 视频问答结果")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--result-json", type=str, required=True, help="攻击阶段生成的 results.json 路径")
    parser.add_argument("--output-json", type=str, required=True, help="评测结果输出路径")
    parser.add_argument("--enable-cudnn", action="store_true", help="默认全局关闭 cuDNN；传入该参数可重新启用")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_app_config(args.config)
    set_seed(config.seed, disable_cudnn=not args.enable_cudnn)
    target_model = build_target_model(config.target_model)

    with Path(args.result_json).open("r", encoding="utf-8") as handle:
        result_json = json.load(handle)

    output_path = Path(args.output_json)
    predictions: list[dict] = []
    skipped: list[dict] = []
    items = result_json.get("results", [])
    total = len(items)

    try:
        for index, item in enumerate(items, start=1):
            sample_id = item["sample_id"]
            question = item.get("question", "")
            ground_truth = item.get("answer", "")
            clean_video_path = item.get("clean_video_path")
            adv_video_path = item.get("adv_video_path")

            try:
                if not clean_video_path or not adv_video_path:
                    raise FileNotFoundError("clean_video_path 或 adv_video_path 缺失。")

                prompt = config.target_model.prompt_template.format(question=question)

                print(f"[{index}/{total}] clean sample_id={sample_id}", flush=True)
                clean_prediction = target_model.answer(clean_video_path, prompt)

                print(f"[{index}/{total}] adv   sample_id={sample_id}", flush=True)
                adv_prediction = target_model.answer(adv_video_path, prompt)

                predictions.append(
                    {
                        "sample_id": sample_id,
                        "question": question,
                        "ground_truth": ground_truth,
                        "clean_prediction": clean_prediction,
                        "adv_prediction": adv_prediction,
                    }
                )
            except Exception as exc:
                skipped.append(
                    {
                        "sample_id": sample_id,
                        "error": str(exc),
                        "clean_video_path": clean_video_path,
                        "adv_video_path": adv_video_path,
                    }
                )
                print(f"[{index}/{total}] skipped sample_id={sample_id}: {exc}", flush=True)

            summary = summarize_video_qa_predictions(predictions)
            output = {
                "summary": summary,
                "num_skipped": len(skipped),
                "predictions": predictions,
                "skipped": skipped,
            }
            write_json(output, output_path)
    finally:
        target_model.close()

    final_summary = summarize_video_qa_predictions(predictions)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
