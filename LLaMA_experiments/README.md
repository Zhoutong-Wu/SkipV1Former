# SkipV1Former — LLaMA Experiments (GaLore-based)

This directory reproduces the LLaMA experiments of the paper using a training pipeline
adapted from [GaLore](https://github.com/jiaweizzhao/GaLore): pretraining on C4 from 60M to
3B parameters (Section 6.2, Fig. 5, Tables 1 and 12), skip-head-ratio ablation (Table 7),
inference memory and speed (Sections 6.3, Figs. 6–7 and 11), and zero-shot evaluation.
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution details.

## 1. Environment

Install PyTorch first (choose the build matching your CUDA), then the remaining
dependencies:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# for zero-shot evaluation
pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"
```

All commands below are run from `LLaMA_experiments/` (the scripts `cd` there
automatically). Training requires CUDA with bfloat16 support (A100 / A800 in the paper).
`wandb` is initialized on rank 0; run `wandb login` beforehand or set
`WANDB_MODE=offline`.

## 2. Pretraining on C4 (Section 6.2, Fig. 5)

The C4 dataset (`allenai/c4`, `en`) is streamed from the Hugging Face Hub. Pick a size and
run the baseline and/or SkipV1Former script:

| Model | Baseline | SkipV1Former | GPUs |
|---|---|---|---|
| 60M  | `scripts/benchmark_c4/llama_60m.sh` | `scripts/benchmark_c4/skip_llama_60m.sh` | 1 |
| 130M | `scripts/benchmark_c4/llama_130m.sh` | `scripts/benchmark_c4/skip_llama_130m.sh` | 2 |
| 350M | `scripts/benchmark_c4/llama_350m.sh` | `scripts/benchmark_c4/skip_llama_350m.sh` | 4 |
| 1B   | `scripts/benchmark_c4/llama_1b.sh` | `scripts/benchmark_c4/skip_llama_1b.sh` | 8 |
| 3B   | `scripts/benchmark_c4/llama_3b.sh` | `scripts/benchmark_c4/skip_llama_3b.sh` | 8 |
| 7B   | `scripts/benchmark_c4/llama_7b.sh` (GaLore-Adam) | — | 64 (8 nodes × 8 GPUs) |

```bash
cd scripts/benchmark_c4
bash skip_llama_130m.sh
```

Hyperparameters follow Table 4 and Appendix B.2 of the paper: AdamW (`beta1=0.9`,
`beta2=0.95`), total batch size 512, sequence length 1024, 10% warmup with cosine decay;
no weight decay / gradient clipping for 60M–350M, weight decay 0.1 and gradient clipping 1.0
for 1B and 3B (peak learning rates 2e-3, 1e-3 and 5e-4 respectively). Checkpoints are saved
to `checkpoints/<experiment>/model_<update_step>/`.

### Model variants

- **Baseline**: `torchrun_main.py` + `peft_pretraining/modeling_llama.py`.
- **SkipV1Former**: `torchrun_main_skip.py` + `peft_pretraining/modeling_llama_skip.py`
  (half of the Value heads in layers 2..L are reused from layer 1).
- **Skip-head ratio ablation (Table 7)**:
  ```bash
  torchrun --standalone --nproc_per_node 8 torchrun_main_skip_ratio.py \
      --model_config configs/llama_1b.json --skip_head_ratio 0.25 \
      --lr 0.001 --rank 1024 --update_proj_gap 200 --batch_size 16 \
      --total_batch_size 512 --num_training_steps 25000 --warmup_steps 2500 \
      --weight_decay 0.1 --grad_clipping 1.0 --dtype bfloat16 --eval_every 1000 \
      --save_dir checkpoints/Skip-LLaMA-1B-ratio25 --name llama1b-skip25
  ```
  `--skip_head_ratio` accepts values in `(0, 1)`; the ratio is stored in the model config.
- **ResFormer variant (optional)**: `torchrun_main_resformer.py` +
  `peft_pretraining/modeling_llama_resformer.py` (same CLI as the baseline).

## 3. Inference benchmark (Sections 6.3, Figs. 6–7 and 11)

`test_infer.py` measures prefill latency, KV-cache growth, peak GPU memory and decoding
throughput for the baseline or SkipV1Former:

```bash
# baseline LLaMA-1B
python test_infer.py --model_type base --model_config configs/llama_1b.json \
    --prefill_len 100 --gen_steps 200 --throughput_tokens 200 --batch_size 1
# SkipV1Former (cache-efficient implementation: only half of V heads are cached per layer)
python test_infer.py --model_type skip --model_config configs/llama_1b.json \
    --prefill_len 100 --gen_steps 200 --throughput_tokens 200 --batch_size 1
```

- `--model_type skip` uses `peft_pretraining/modeling_llama_skip_n.py`, which stores only
  the computed half of the Value heads in each layer's cache and reconstructs the full
  Value from layer 0's cached heads during decoding (Fig. 11).
- `--model_config` points to one of the JSON files in `configs/` (e.g. `llama_1b.json`,
  `llama_350m.json`, `llama_7b.json`); sequence length is extended automatically when
  `prefill_len + gen_steps` exceeds the configured context length.
- `--use_argmax` uses greedy tokens instead of random tokens; `--fp16` runs in half
  precision. Sample plots from the paper's inference experiments are in `assets/`.

## 4. Zero-shot evaluation (Tables 1 and 12)

```bash
# Standard MHA checkpoints (HF lm_eval CLI)
bash eval_all.sh checkpoints/LLaMA-350M/model_15001

# SkipV1Former / other custom-architecture checkpoints
bash eval_skip.sh checkpoints/Skip-LLaMA-60M/model_2501
MODEL_TYPE=skip_ratio bash eval_skip.sh checkpoints/Skip-LLaMA-1B-ratio25/model_25001
```

Both scripts accept one or more checkpoint directories as arguments and evaluate the 9
tasks used in the paper (`arc_challenge, arc_easy, boolq, hellaswag, openbookqa, piqa, rte,
sciq, winogrande`, zero-shot) with the `t5-base` tokenizer. Results are saved under
`results/<run_name>/`. `eval_skip.sh` calls `run_lm_eval.py`, whose `--model_type` selects
the modeling file (`skip`, `skip_ratio`, `resformer`, `base`).

## 5. Files

```
configs/                    LLaMA model configs (60M ... 7B, plus 20M-250M variants)
peft_pretraining/           Modeling files and training utilities
  modeling_llama.py         baseline MHA LLaMA
  modeling_llama_skip.py    SkipV1Former (training)
  modeling_llama_skip_ratio.py  SkipV1Former with configurable skip ratio
  modeling_llama_skip_n.py  SkipV1Former with KV-cache-efficient decoding (test_infer)
  modeling_llama_resformer.py   ResFormer variant
galore_torch/               AdamW / optional GaLore optimizers (from GaLore)
torchrun_main*.py           Training entry points (one per architecture)
test_infer.py               Inference memory / speed benchmark
run_lm_eval.py              Zero-shot evaluation with the custom modeling files
eval_all.sh, eval_skip.sh   Evaluation wrappers
scripts/benchmark_c4/       Training scripts for 60M, 130M, 350M, 1B, 3B, 7B
scripts/single_gpu/         Single-GPU 7B scripts (8-bit GaLore-Adam)
assets/                     Example inference plots from the paper
```
