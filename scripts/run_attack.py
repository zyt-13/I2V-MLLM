from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from i2v_attack.config import load_app_config
from i2v_attack.data.manifest import load_manifest
from i2v_attack.pipelines.generate_adversarial import run_attack_pipeline
from i2v_attack.utils.env import apply_cuda_visible_devices, apply_runtime_env
from i2v_attack.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 I2V-MLLM 对抗攻击复现流程")
    parser.add_argument("--config", type=str, required=True, help="攻击配置文件路径")
    parser.add_argument("--manifest", type=str, required=True, help="样本 manifest 路径")
    parser.add_argument("--output-dir", type=str, required=True, help="输出目录")
    parser.add_argument("--gpu-id", type=int, default=None, help="单卡运行时使用的 GPU 编号，例如 0 或 1")
    parser.add_argument("--enable-cudnn", action="store_true", help="默认全局关闭 cuDNN；传入该参数可重新启用")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_cuda_visible_devices(args.gpu_id)
    config = load_app_config(args.config)
    apply_runtime_env(config.runtime)
    set_seed(config.seed, disable_cudnn=not args.enable_cudnn)
    samples = load_manifest(args.manifest)
    run_attack_pipeline(config=config, samples=samples, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
