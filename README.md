# SkipV1Former

Official code for the paper:

> **Improving Model Representation and Reducing KV Cache via Skip Connections with First Value Heads**
> Zhoutong Wu, Yuan Zhang, Yiming Dong, Chenheng Zhang, Cong Fang, Kun Yuan, Zhouchen Lin
> *Advances in Neural Information Processing Systems (NeurIPS 2025)*

SkipV1Former is a simple architectural modification for decoder-only Transformers: from the
second block onward, each layer reuses the second half of its Value heads from the very first
layer and computes only the other half itself. This halves the $W_V$ projection from layer 2
onward, reduces the KV cache by ~25% (nearly 50% when combined with YOCO), and improves
perplexity over standard MHA Transformers.

The repository contains two experiment suites:

| Directory | Base codebase | Paper experiments |
|---|---|---|
| [`GPT_experiments/`](GPT_experiments) | [DenseFormer](https://github.com/epfml/DenseFormer) | GPT-2 pretraining on OpenWebText2 (Fig. 4, Tables 8–11), ablations (Fig. 9, Table 7), uptraining (Fig. 8), GQA/MLA composition (Table 2), attention visualizations (Figs. 13–14) |
| [`LLaMA_experiments/`](LLaMA_experiments) | [GaLore](https://github.com/jiaweizzhao/GaLore) | LLaMA pretraining on C4 from 60M to 3B (Fig. 5, Tables 1, 4, 12), skip-ratio ablation (Table 7), inference memory and speed (Figs. 6–7, 11) |

## Installation

```bash
git clone https://github.com/Zhoutong-Wu/SkipV1Former.git
cd SkipV1Former

# PyTorch first (choose the build matching your CUDA, e.g. CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# GPT-2 suite
pip install -r GPT_experiments/requirements.txt

# LLaMA suite
pip install -r LLaMA_experiments/requirements.txt
```

Optional, for zero-shot downstream evaluation: `pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"`.
Plotting scripts in `GPT_experiments/main_post*.py` additionally need `seaborn`.

## Quick start

### GPT-2 on OpenWebText2 (`GPT_experiments/`)

```bash
cd GPT_experiments
# SkipV1Former, GPT2-125M (default size), 40K iterations, effective batch size 120
python main.py --model skipv1former --model_size 125m --iterations 40000

# Baselines / variants: --model base | denseformer | resformer | yoco | cla | skipv1
```

The dataset is downloaded/tokenized automatically by `data/openwebtext2.py` on first use
(stored under `GPT_experiments/data/datasets/openwebtext2/`). Sizes `125m`, `200m`, `355m`,
`550m` follow Table 3 of the paper via `--model_size`. See
[`GPT_experiments/README.md`](GPT_experiments/README.md) for uptraining, GQA/MLA,
evaluation and visualization commands.

### LLaMA on C4 (`LLaMA_experiments/`)

```bash
cd LLaMA_experiments/scripts/benchmark_c4
# Baseline vs SkipV1Former at a given scale, e.g. LLaMA-130M (2 GPUs)
bash llama_130m.sh
bash skip_llama_130m.sh
```

See [`LLaMA_experiments/README.md`](LLaMA_experiments/README.md) for all sizes, the
skip-ratio / ResFormer variants, the inference benchmark (`test_infer.py`) and evaluation.

## Model variants

### GPT-2 suite (`GPT_experiments/models/`)

| `--model` | Architecture | Notes |
|---|---|---|
| `base` | MHA Transformer | baseline |
| `skipv1former` | SkipV1Former | fused-QKV implementation used for GPT-2 pretraining and attention visualization |
| `skipv1` | SkipV1Former | separate Q/K/V projections; target format of the uptraining conversion script |
| `denseformer` | DenseFormer | feature-augmentation baseline |
| `resformer` | ResFormer | feature-augmentation baseline |
| `yoco` | V-only YOCO | layer-replacement KV baseline |
| `cla` | V-only CLA | layer-replacement KV baseline |
| `skipv2former` | SkipV2 | ablation: reuse layer-2 Values instead of layer-1 |
| `skipkv1former` | SkipKV1Former | ablation: reuse both first-layer K and V (Appendix C.5) |
| `skip_yoco` | SkipV1-YOCO | ablation: SkipV1Former + YOCO key sharing (Appendix C.5) |
| GQA / MLA / LLaMA-style | `base_gqa`, `skip_gqa`, `base_mla`, `skip_mla`, `base_llama`, `skip_llama` | run with `main_mla.py --arch <name>` (Table 2) |

### LLaMA suite (`LLaMA_experiments/`)

| Entry script | Modeling file | Purpose |
|---|---|---|
| `torchrun_main.py` | `peft_pretraining/modeling_llama.py` | baseline MHA LLaMA |
| `torchrun_main_skip.py` | `peft_pretraining/modeling_llama_skip.py` | SkipV1Former (50% skip ratio) |
| `torchrun_main_skip_ratio.py` | `peft_pretraining/modeling_llama_skip_ratio.py` | SkipV1Former with `--skip_head_ratio` (Table 7) |
| `torchrun_main_resformer.py` | `peft_pretraining/modeling_llama_resformer.py` | ResFormer variant |
| `test_infer.py` | `modeling_llama.py` / `modeling_llama_skip_n.py` | KV-cache and throughput benchmark (Figs. 6–11); the `skip_n` model stores only half of the Value heads per layer in the cache |

## Citation

```bibtex
@inproceedings{wu2025skipv1former,
  title     = {Improving Model Representation and Reducing {KV} Cache via Skip Connections with First Value Heads},
  author    = {Wu, Zhoutong and Zhang, Yuan and Dong, Yiming and Zhang, Chenheng and Fang, Cong and Yuan, Kun and Lin, Zhouchen},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

## Acknowledgements and license

This repository is released under the Apache 2.0 License (see [`LICENSE`](LICENSE)).
The GPT-2 experiments are adapted from
[DenseFormer](https://github.com/epfml/DenseFormer) (Apache 2.0), and the LLaMA experiments
are adapted from [GaLore](https://github.com/jiaweizzhao/GaLore) (Apache 2.0). See
`THIRD_PARTY_NOTICES.md` in each subdirectory for details.
