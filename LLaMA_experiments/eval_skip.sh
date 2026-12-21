#!/usr/bin/env bash
# Zero-shot evaluation of SkipV1Former checkpoints via run_lm_eval.py with the
# custom modeling files (paper Table 1 / Table 12).
#
# Usage:
#   bash eval_skip.sh [MODEL_DIR ...]
# Optional environment variables:
#   MODEL_TYPE=skip|skip_ratio|resformer|base   (default: skip)
#   MODEL_CONFIG=configs/llama_60m.json         (default)
#   DEVICE=cuda:0  BATCH_SIZE=16  BASE_OUTPUT_DIR=results
set -euo pipefail
cd "$(dirname "$0")"

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MODEL_TYPE="${MODEL_TYPE:-skip}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/llama_60m.json}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-results}"

if [ "$#" -gt 0 ]; then
  MODEL_PATHS=("$@")
else
  MODEL_PATHS=("checkpoints/Skip-LLaMA-60M/model_2501")
fi

for MODEL_DIR in "${MODEL_PATHS[@]}"; do
  parent=$(dirname "${MODEL_DIR}")
  MODEL_NAME=$(basename "${parent}")
  OUTPUT_PATH="${BASE_OUTPUT_DIR}/${MODEL_NAME}"

  echo "=== Evaluating ${MODEL_NAME} (${MODEL_TYPE}) ==="
  python run_lm_eval.py \
    --model_config "${MODEL_CONFIG}" \
    --model_type "${MODEL_TYPE}" \
    --continue_from "${MODEL_DIR}" \
    --device "${DEVICE}" \
    --batch_size "${BATCH_SIZE}" \
    --output_path "${OUTPUT_PATH}"
  echo "=> Results saved to ${OUTPUT_PATH}"
done
