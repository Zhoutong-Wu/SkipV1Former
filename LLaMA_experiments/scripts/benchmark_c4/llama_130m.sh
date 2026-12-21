#!/usr/bin/env bash
# LLaMA-130M baseline (MHA Transformer), AdamW, 2 GPU(s), 1 node.
cd "$(dirname "$0")/../.."   # run from LLaMA_experiments/
set -e
lr=0.002
wd=0
name="llama130m-base-adamw-lr0.002-wd0"
torchrun --standalone --nproc_per_node 2 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr $lr \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 64 \
    --total_batch_size 512 \
    --num_training_steps 5000 \
    --warmup_steps 500 \
    --weight_decay $wd \
    --dtype bfloat16 \
    --eval_every 1000 \
    --save_every 2500 \
    --save_dir checkpoints/LLaMA-130M \
    --name $name
