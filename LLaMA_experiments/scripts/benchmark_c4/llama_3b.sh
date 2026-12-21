#!/usr/bin/env bash
# LLaMA-3B baseline (MHA Transformer), AdamW, 8 GPU(s), 1 node.
cd "$(dirname "$0")/../.."   # run from LLaMA_experiments/
set -e
lr=0.0005
wd=0.1
name="llama3b-base-adamw-lr0.0005-wd0.1"
torchrun --standalone --nproc_per_node 8 torchrun_main.py \
    --model_config configs/llama_3b.json \
    --lr $lr \
    --rank 1024 \
    --update_proj_gap 200 \
    --batch_size 8 \
    --total_batch_size 512 \
    --num_training_steps 30000 \
    --warmup_steps 3000 \
    --weight_decay $wd \
    --dtype bfloat16 \
    --eval_every 1000 \
    --save_dir checkpoints/LLaMA-3B \
    --name $name \
    --grad_clipping 1.0 \
    --max_length 1024
