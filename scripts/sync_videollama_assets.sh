#!/usr/bin/env bash
set -euo pipefail

# 将服务器上已经存在的 Video-LLaMA 相关代码、权重与依赖资源
# 统一收拢到 I2V/eval_models/Video-LLaMA 目录下。
#
# 默认使用软链接，避免大文件重复占空间。
# 如需真实复制，可传入: --mode copy

MODE="link"
if [[ "${1:-}" == "--mode" ]]; then
  MODE="${2:-link}"
fi

if [[ "$MODE" != "link" && "$MODE" != "copy" ]]; then
  echo "Unsupported mode: $MODE"
  echo "Usage: bash scripts/sync_videollama_assets.sh [--mode link|copy]"
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_ROOT="${PROJECT_ROOT}/eval_models/Video-LLaMA"

SOURCE_REPO="/data1/models/Video-LLaMA"
SOURCE_FINETUNE="/data1/models/video-llama/finetune-vicuna7b-v2.pth"
SOURCE_EVA="/data1/models/video-llama/pretrained_weights/eva_vit_g.pth"
SOURCE_QFORMER="/data1/models/blip/blip2_pretrained_flant5xxl.pth"
SOURCE_BERT="/data1/models/bert-base-uncased"
SOURCE_LLAMA="/data1/models/miniGPT4/vicuna-7b"

mkdir -p "${TARGET_ROOT}/repo"
mkdir -p "${TARGET_ROOT}/weights"
mkdir -p "${TARGET_ROOT}/resources"
mkdir -p "${TARGET_ROOT}/base_models"

link_or_copy() {
  local src="$1"
  local dst="$2"

  if [[ ! -e "$src" ]]; then
    echo "Skip missing source: $src"
    return 0
  fi

  rm -rf "$dst"

  if [[ "$MODE" == "link" ]]; then
    ln -s "$src" "$dst"
  else
    cp -a "$src" "$dst"
  fi

  echo "Synced: $src -> $dst"
}

link_or_copy "$SOURCE_REPO" "${TARGET_ROOT}/repo/Video-LLaMA"
link_or_copy "$SOURCE_FINETUNE" "${TARGET_ROOT}/weights/finetune-vicuna7b-v2.pth"
link_or_copy "$SOURCE_EVA" "${TARGET_ROOT}/weights/eva_vit_g.pth"
link_or_copy "$SOURCE_QFORMER" "${TARGET_ROOT}/weights/blip2_pretrained_flant5xxl.pth"
link_or_copy "$SOURCE_BERT" "${TARGET_ROOT}/resources/bert-base-uncased"
link_or_copy "$SOURCE_LLAMA" "${TARGET_ROOT}/base_models/vicuna-7b"

cat > "${TARGET_ROOT}/notes.md" <<EOF
# Video-LLaMA 本地整理说明

- mode: ${MODE}
- repo: ${TARGET_ROOT}/repo/Video-LLaMA
- finetune weights: ${TARGET_ROOT}/weights/finetune-vicuna7b-v2.pth
- eva vit weights: ${TARGET_ROOT}/weights/eva_vit_g.pth
- qformer weights: ${TARGET_ROOT}/weights/blip2_pretrained_flant5xxl.pth
- bert resources: ${TARGET_ROOT}/resources/bert-base-uncased
- vicuna base model: ${TARGET_ROOT}/base_models/vicuna-7b

建议后续把评测配置逐步切换到这个目录结构，避免继续散落引用 /data1/models 下的不同位置。
EOF

echo
echo "Done. Collected assets under: ${TARGET_ROOT}"
echo "Current mode: ${MODE}"
