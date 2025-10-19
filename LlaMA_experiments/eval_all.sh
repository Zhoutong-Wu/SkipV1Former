#!/usr/bin/env bash
set -euo pipefail
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}"
TASKS="piqa,openbookqa,winogrande,hellaswag,arc_challenge,arc_easy,sciq,rte,boolq"
DEVICE="cuda:0"
BATCH_SIZE=16
TOKENIZER="t5-base"
BASE_OUTPUT_DIR="results"
MODEL_PATHS=(
  "/data2/ztwu/checkpoints/LLaMA-350M/model_15001"
)
for MODEL_DIR in "${MODEL_PATHS[@]}"; do
  parent=$(dirname "$MODEL_DIR")
  MODEL_NAME=$(basename "${parent}")
  OUTPUT_PATH="${BASE_OUTPUT_DIR}/${MODEL_NAME}"

  echo "=== Evaluating ${MODEL_NAME} ==="
  lm_eval \
    --model hf \
    --trust_remote_code \
    --model_args "pretrained=${MODEL_DIR},tokenizer=${TOKENIZER}" \
    --tasks "${TASKS}" \
    --device "${DEVICE}" \
    --batch_size "${BATCH_SIZE}" \
    --output_path "${OUTPUT_PATH}"
  echo "=> Results saved to ${OUTPUT_PATH}"
  echo
done