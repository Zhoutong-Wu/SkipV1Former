#!/usr/bin/env bash
# Zero-shot evaluation of standard MHA LLaMA checkpoints with lm-evaluation-harness
# (paper Table 1 / Table 12).
#
# Usage:
#   bash eval_all.sh [MODEL_DIR ...]
# If no directories are given, the example checkpoint below is evaluated.
# Install the harness first:
#   pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"
set -euo pipefail
cd "$(dirname "$0")"

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}"
TASKS="piqa,openbookqa,winogrande,hellaswag,arc_challenge,arc_easy,sciq,rte,boolq"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
TOKENIZER="${TOKENIZER:-t5-base}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-results}"

if [ "$#" -gt 0 ]; then
  MODEL_PATHS=("$@")
else
  MODEL_PATHS=("checkpoints/LLaMA-350M/model_15001")
fi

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
