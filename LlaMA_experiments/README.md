# SkipV1Former — LLaMA Experiments (GaLore-based, minimal)

This directory reproduces **LLaMA-side** results using a pipeline adapted from
[GaLore](https://github.com/jiaweizzhao/GaLore), **keeping only the basic training features**
(no subspace/quantization paths).
See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for details.

## 1. Environment

> We recommend installing PyTorch by platform first, then the remaining deps.

```bash

# Install experiment dependencies
pip install -r exp_requirements.txt

# Install the LM Evaluation Harness for automatic benchmark tasks
pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"