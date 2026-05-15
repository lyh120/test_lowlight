#!/usr/bin/env bash
set -euo pipefail

# RetinexFormer external pseudo-GT backend for train.py.
#
# Expected caller contract:
#   bash scripts/generate_retinexformer_pseudo_gt.sh \
#     --input_dir <exported_input_dir> \
#     --output_dir <pseudo_gt_cache_dir> \
#     --scene_name <scene_name> \
#     --enhance_ratio <enhance_ratio> \
#     --gpu <gpu_id>
#
# train.py is responsible for activating the conda environment when
# --pseudo_gt_conda_env is provided. This script only runs inside that
# already-activated subprocess, so the main LL-Gaussian environment is unchanged.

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
      echo "[RetinexFormer pseudo-GT] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$INPUT_DIR" || -z "$OUTPUT_DIR" ]]; then
  echo "[RetinexFormer pseudo-GT] --input_dir and --output_dir are required." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RETINEXFORMER_DIR="${RETINEXFORMER_DIR:-${PROJECT_ROOT}/submodules/Retinexformer}"

# Defaults follow the command you used before. Override these from the shell
# before launching train.py if you want to test a different RetinexFormer config.
RETINEXFORMER_OPT="${RETINEXFORMER_OPT:-Options/RetinexFormer_LOL_v2_real_chocolate.yml}"
RETINEXFORMER_WEIGHTS="${RETINEXFORMER_WEIGHTS:-pretrained_weights/LOL_v2_real.pth}"
RETINEXFORMER_DATASET="${RETINEXFORMER_DATASET:-LOL_v2_real}"

OPT_PATH="${RETINEXFORMER_DIR}/${RETINEXFORMER_OPT}"
WEIGHTS_PATH="${RETINEXFORMER_DIR}/${RETINEXFORMER_WEIGHTS}"
FALLBACK_OPT_PATH="${RETINEXFORMER_DIR}/Options/RetinexFormer_LOL_v2_real.yml"

if [[ ! -d "$RETINEXFORMER_DIR" ]]; then
  echo "[RetinexFormer pseudo-GT] RetinexFormer directory not found: ${RETINEXFORMER_DIR}" >&2
  exit 1
fi

if [[ ! -f "$OPT_PATH" ]]; then
  if [[ "$RETINEXFORMER_OPT" == "Options/RetinexFormer_LOL_v2_real_chocolate.yml" && -f "$FALLBACK_OPT_PATH" ]]; then
    echo "[RetinexFormer pseudo-GT] Default chocolate option file not found, fallback to ${FALLBACK_OPT_PATH}" >&2
    OPT_PATH="$FALLBACK_OPT_PATH"
  else
    echo "[RetinexFormer pseudo-GT] Option file not found: ${OPT_PATH}" >&2
    echo "[RetinexFormer pseudo-GT] Set RETINEXFORMER_OPT=Options/your_config.yml if needed." >&2
    exit 1
  fi
fi

if [[ ! -f "$WEIGHTS_PATH" ]]; then
  echo "[RetinexFormer pseudo-GT] Weights file not found: ${WEIGHTS_PATH}" >&2
  echo "[RetinexFormer pseudo-GT] Set RETINEXFORMER_WEIGHTS=path/to/weights.pth if needed." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

WORK_DIR="${OUTPUT_DIR}/_retinexformer_work"
LQ_DIR="${WORK_DIR}/lq"
GT_DIR="${WORK_DIR}/gt"
TEMP_OPT="${WORK_DIR}/retinexformer_pseudo_gt.yml"
mkdir -p "$LQ_DIR" "$GT_DIR"

echo "[RetinexFormer pseudo-GT] scene=${SCENE_NAME:-unknown}, enhance_ratio=${ENHANCE_RATIO:-unknown}, gpu=${GPU}"
echo "[RetinexFormer pseudo-GT] input=${INPUT_DIR}"
echo "[RetinexFormer pseudo-GT] output=${OUTPUT_DIR}"

# RetinexFormer's LOL_v2_real test path reads dataroot_lq/dataroot_gt from YAML
# and zips both lists. We copy input images to both folders; GT is only a dummy
# counterpart for the test script bookkeeping and is not used by LL-Gaussian.
find "$LQ_DIR" -maxdepth 1 -type f -name '*.png' -delete
find "$GT_DIR" -maxdepth 1 -type f -name '*.png' -delete

shopt -s nullglob
for image_path in "$INPUT_DIR"/*.png; do
  image_name="$(basename "$image_path")"
  cp -f "$image_path" "${LQ_DIR}/${image_name}"
  cp -f "$image_path" "${GT_DIR}/${image_name}"
done
shopt -u nullglob

if ! ls "$LQ_DIR"/*.png >/dev/null 2>&1; then
  echo "[RetinexFormer pseudo-GT] No PNG inputs found in ${INPUT_DIR}" >&2
  exit 1
fi

python - "$OPT_PATH" "$TEMP_OPT" "$LQ_DIR" "$GT_DIR" <<'PY'
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
lq_dir = Path(sys.argv[3]).resolve().as_posix()
gt_dir = Path(sys.argv[4]).resolve().as_posix()

lines = src.read_text(encoding="utf-8").splitlines()
out = []
seen_lq = False
seen_gt = False

for line in lines:
    stripped = line.lstrip()
    indent = line[: len(line) - len(stripped)]
    if stripped.startswith("dataroot_lq:"):
        out.append(f"{indent}dataroot_lq: {lq_dir}")
        seen_lq = True
    elif stripped.startswith("dataroot_gt:"):
        out.append(f"{indent}dataroot_gt: {gt_dir}")
        seen_gt = True
    else:
        out.append(line)

if not seen_lq:
    raise SystemExit("dataroot_lq not found in RetinexFormer option file")
if not seen_gt:
    raise SystemExit("dataroot_gt not found in RetinexFormer option file")

dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(out) + "\n", encoding="utf-8")
PY

cd "$RETINEXFORMER_DIR"

# RetinexFormer's test entrypoint is executed as a file under Enhancement/,
# which means sibling packages like basicsr are not always discoverable from
# sys.path[0]. Inject both the repo root and Enhancement directory explicitly.
if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${RETINEXFORMER_DIR}:${RETINEXFORMER_DIR}/Enhancement:${PYTHONPATH}"
else
  export PYTHONPATH="${RETINEXFORMER_DIR}:${RETINEXFORMER_DIR}/Enhancement"
fi

# For pseudo-GT generation we always need the generic paired-image code path
# that reads dataroot_lq/dataroot_gt from YAML. RetinexFormer's SDSD/SID/SMID
# dataset flags trigger specialized loaders with fixed directory assumptions and
# may produce empty test sets for our exported inputs.
RUNTIME_DATASET="$RETINEXFORMER_DATASET"
case "$RETINEXFORMER_DATASET" in
  SDSD_indoor|SDSD_outdoor|SID|SMID)
    echo "[RetinexFormer pseudo-GT] dataset=${RETINEXFORMER_DATASET} uses specialized loader; forcing runtime dataset to LOL_v2_real for generic paired-input inference."
    RUNTIME_DATASET="LOL_v2_real"
    ;;
esac

python Enhancement/test_from_dataset.py \
  --opt "$TEMP_OPT" \
  --weights "$WEIGHTS_PATH" \
  --dataset "$RUNTIME_DATASET" \
  --result_dir "${WORK_DIR}/result_dir" \
  --output_dir "$OUTPUT_DIR" \
  --gpus "$GPU"

echo "[RetinexFormer pseudo-GT] Finished writing pseudo GT to ${OUTPUT_DIR}"
