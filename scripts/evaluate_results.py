from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2v_attack.evaluation.metrics import summarize_attack_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总 I2V-MLLM 复现项目的攻击结果")
    parser.add_argument("--result-json", type=str, required=True, help="results.json 路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.result_json).open("r", encoding="utf-8") as handle:
        result_json = json.load(handle)

    summary = summarize_attack_results(result_json)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
