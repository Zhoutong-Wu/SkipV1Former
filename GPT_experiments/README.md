# SkipV1Former — GPT Experiments (DenseFormer-based)

This directory reproduces the GPT-2 experiments of the paper using a codebase adapted from
[DenseFormer](https://github.com/epfml/DenseFormer): GPT-2 pretraining on OpenWebText2
(Section 6.1, Fig. 4, Tables 8–11), ablations (Fig. 9), uptraining (Section 6.4, Fig. 8),
GQA/MLA composition (Section 6.4, Table 2) and attention visualizations (Appendix C.2,
Figs. 13–14).

## Environment

```bash
# PyTorch first (choose the build matching your CUDA)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# optional, for main_post*.py plotting scripts
pip install seaborn
# optional, for run_lm_eval.py
pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"
```

## Data

No manual preparation is needed: `data/openwebtext2.py` downloads
`the_pile_openwebtext2` from the Hugging Face Hub and tokenizes it with the GPT-2
tokenizer on first run, writing `data/datasets/openwebtext2/{train,val}.bin`.
The directory can be pre-populated manually if you want to share the tokenized files.

## Models

All models are selected with `--model` (see `models/__init__.py`):

| `--model` | Description |
|---|---|
| `base` | standard MHA Transformer (baseline) |
| `skipv1former` | **SkipV1Former** (fused QKV; used for the GPT-2 pretraining results and `main_post_skip.py`) |
| `skipv1` | **SkipV1Former** with separate `q_proj`/`k_proj`/`v_proj`/`c_proj` projections, matching the checkpoints produced by `checkpoint_converting_gpt2.py` |
| `denseformer`, `resformer` | feature-augmentation baselines |
| `yoco`, `cla` | V-only (cross-layer Value sharing) KV-cache baselines |
| `skipv2former` | ablation: reuse layer-2 Values (SkipV2) |
| `skipkv1former` | ablation: reuse first-layer Keys and Values (Appendix C.5) |
| `skip_yoco` | ablation: SkipV1Former + YOCO key sharing (Appendix C.5) |

Model sizes follow Table 3 of the paper and are selected with `--model_size`:
`125m` (default), `200m`, `355m`, `550m`. Each preset sets `batch_size`, `acc_steps`,
`n_head`, `n_layer`, `num_skip_head`, `n_embd` and the default learning rate
(effective batch size `batch_size * acc_steps = 120`). Any of them can still be
overridden on the command line.

## Pretraining (Section 6.1, Fig. 4)

```bash
python main.py --model skipv1former --model_size 125m --iterations 40000 --lr 1e-3
python main.py --model base          --model_size 125m --iterations 40000 --lr 1e-3

# other variants at any size, e.g.
python main.py --model resformer     --model_size 355m --iterations 40000
python main.py --model denseformer   --model_size 355m --iterations 40000
python main.py --model yoco          --model_size 355m --iterations 40000
python main.py --model cla           --model_size 355m --iterations 40000
```

Default optimizer settings: AdamW (`beta1=0.9`, `beta2=0.95`), weight decay 0.1,
10% warmup + cosine schedule, dropout 0.2, sequence length 1024, bfloat16, gradient
clipping 1.0. Add `--wandb --wandb_project <name>` to log to Weights & Biases.

Checkpoints and `summary.json` are written to
`exps/<dataset>/<model>/<exp_name>/`. Use `--exp_name <name>` for a fixed directory.

## Ablations (Fig. 9, Table 7)

- Skip-head ratio (Fig. 9a, Table 7): `--model skipv1former --num_skip_head <k>` gives a
  skip ratio of `k / n_head` (e.g. 6/12 = 50% by default; 3 = 25%, 9 = 75%).
- Skip layer / no skip (Fig. 9b): `--model skipv2former` (SkipV2) and `--model skipv1`
  (SkipV1). Models without skip connections and halved `W_V` (SkipV0), as well as SkipV3 /
  SkipV4, are not included as separate model files.

## Uptraining from an MHA checkpoint (Section 5.1, Fig. 8)

1. Convert a trained `base` checkpoint into `skipv1` format:

```bash
python checkpoint_converting_gpt2.py \
    --src exps/owt2/base/<base_exp_name> \
    --dst exps/owt2/skipv1/<base_exp_name> \
    --method avg        # mean pooling of V heads; alternatives: svd, topk, topk1
```

2. Continue training the converted model in a new experiment directory (use `--exp_name`
   so the output directory differs from the converted checkpoint directory). The learning
   rate `1.5e-4` and a fraction of the original iterations (e.g. 10–15% of 40K) worked best
   in the paper:

```bash
python main.py --model skipv1 \
    --resume_ckpt exps/owt2/skipv1/<base_exp_name> \
    --exp_name skipv1_uptrain \
    --iterations 4000 --lr 1.5e-4 --dropout 0.0
```

The converter updates `summary.json` with `"model": "skipv1"` and drops the incompatible
optimizer/scheduler states from the source checkpoint.

## Composing with GQA / MLA (Section 6.4, Table 2)

`main_mla.py` runs the LLaMA-350M-style GQA / MLA / LLaMA models on OpenWebText2 with
optional SkipV1Former, using the same data pipeline as `main.py`:

```bash
# Use --model_size 355m (batch size 20) to match the GPT2-355M / LLaMA-350M setting of Table 2.
python main_mla.py --arch base_gqa --model_size 355m --iterations 40000     # GQA baseline
python main_mla.py --arch skip_gqa --model_size 355m --iterations 40000     # SkipV1Former-GQA
python main_mla.py --arch base_mla --model_size 355m --iterations 40000     # MLA baseline
python main_mla.py --arch skip_mla --model_size 355m --iterations 40000     # SkipV1Former-MLA
# additional LLaMA-style variants: base_llama, skip_llama
```

`--arch` accepts `base_gqa`, `skip_gqa`, `base_mla`, `skip_mla`, `base_llama`, `skip_llama`.
Model hyperparameters are the defaults of `ModelArgs` in the corresponding file
(dim 1024, 24 layers, 16 heads; GQA group size 2; MLA `kv_lora_rank=256`,
`qk_rope_head_dim=32`).

## Evaluation

- Validation loss during pretraining is logged periodically by `main.py` and stored in
  `<ckpt_path>/summary.json`.
- Full validation-set evaluation:

```bash
python eval.py --checkpoint exps/owt2/skipv1former/<exp_name> --eval_sample_size 1000000
```

- Zero-shot downstream tasks (Tables 8–11) with `lm-evaluation-harness`:

```bash
python run_lm_eval.py --resume_ckpt exps/owt2/skipv1former/<exp_name>
```

## Attention visualizations (Appendix C.2, Figs. 13–14)

`main_post.py` (for the `base` model) and `main_post_skip.py` (for `skipv1former`) load a
trained checkpoint, accumulate mean attention maps over a validation batch and save
head–head and token–token cosine similarity heatmaps (PDF) to
`results_base_folder`:

```bash
python main_post_skip.py --resume_ckpt exps/owt2/skipv1former/<exp_name>
python main_post.py      --resume_ckpt exps/owt2/base/<exp_name>
```

The heatmaps of the last layer are written to
`<results_base_folder>/head_similarity_layer{L}.pdf` and
`<results_base_folder>/token_cosine_layer{L}.pdf` (default folder `./exps`).

## License note

The GPT-2 code is adapted from DenseFormer under the Apache License 2.0; see
`THIRD_PARTY_NOTICES.md` and the repository root `LICENSE`.
