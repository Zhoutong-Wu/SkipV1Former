set -euo pipefail
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}"
DEVICE="cuda:0"
BATCH_SIZE=16
TOKENIZER="t5-base"
BASE_OUTPUT_DIR="results"
MODEL_PATHS=(
  "checkpoints/Skip-LLaMA-60M/model_2501"
)
for MODEL_DIR in "${MODEL_PATHS[@]}"; do
  parent=$(dirname "$MODEL_DIR")
  MODEL_NAME=$(basename "${parent}")
  OUTPUT_PATH="${BASE_OUTPUT_DIR}/${MODEL_NAME}"

python run_lm_eval.py \
    --model_config configs/llama_60m.json \
    --continue_from "${MODEL_DIR}" \
    --device "${DEVICE}" \
    --batch_size "${BATCH_SIZE}" \
    --output_path "${OUTPUT_PATH}" 
done