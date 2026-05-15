#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR=""
OUTPUT_DIR=""
SCENE_NAME=""
ENHANCE_RATIO=""
GPU="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input_dir)
      INPUT_DIR="$2"
      shift 2
      ;;
    --output_dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --scene_name)
      SCENE_NAME="$2"
      shift 2
      ;;
    --enhance_ratio)
      ENHANCE_RATIO="$2"
      shift 2
      ;;
    --gpu)
      GPU="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$INPUT_DIR" || -z "$OUTPUT_DIR" ]]; then
  echo "Usage: $0 --input_dir DIR --output_dir DIR --scene_name NAME --enhance_ratio RATIO --gpu GPU" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
export CUDA_VISIBLE_DEVICES="$GPU"

echo "[pseudo-gt example] scene: $SCENE_NAME"
echo "[pseudo-gt example] enhance_ratio: $ENHANCE_RATIO"
echo "[pseudo-gt example] input_dir: $INPUT_DIR"
echo "[pseudo-gt example] output_dir: $OUTPUT_DIR"
echo "[pseudo-gt example] gpu: $GPU"

# Replace this block with your real external enhancement command.
# Contract:
#   1. Read RGB PNG images from "$INPUT_DIR".
#   2. Write enhanced RGB PNG images to "$OUTPUT_DIR".
#   3. Preserve file names, e.g. 0.png -> 0.png.
#
# Example:
# python external_pseudo_gt/your_model/infer.py \
#   --input_dir "$INPUT_DIR" \
#   --output_dir "$OUTPUT_DIR" \
#   --weights external_pseudo_gt/your_model/checkpoints/model.pth

# Placeholder behavior: copy inputs to outputs so the pipeline can be tested.
find "$INPUT_DIR" -maxdepth 1 -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) -print0 |
while IFS= read -r -d '' image_path; do
  cp "$image_path" "$OUTPUT_DIR/$(basename "$image_path")"
done

echo "[pseudo-gt example] done"
