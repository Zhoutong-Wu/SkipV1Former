#!/usr/bin/env bash
# LLaMA-350M baseline (MHA Transformer), AdamW, 4 GPU(s), 1 node.
cd "$(dirname "$0")/../.."   # run from LLaMA_experiments/
set -e
lr=0.002
wd=0
name="llama350m-base-adamw-lr0.002-wd0"
torchrun --standalone --nproc_per_node 4 torchrun_main.py \
    --model_config configs/llama_350m.json \
    --lr $lr \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 32 \
    --total_batch_size 512 \
    --num_training_steps 15000 \
    --warmup_steps 1500 \
    --weight_decay $wd \
    --dtype bfloat16 \
    --eval_every 1000 \
    --save_dir checkpoints/LLaMA-350M \
    --name $name
