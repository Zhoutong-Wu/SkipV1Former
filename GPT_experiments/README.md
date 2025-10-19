# SkipV1Former — GPT Experiments (DenseFormer-based)

This directory reproduces the **GPT-side** experiments in our paper using a codebase
**adapted from [DenseFormer](https://github.com/epfml/DenseFormer)**.

- **Goal**: one-command reproduction of GPT results (training + optional evaluation).
- **Scope**: GPT-style causal LM on small/medium open datasets for quick verification;
  larger runs follow the same scripts/configs with adjusted batch/steps.

> Upstream reference: *DenseFormer / `experiments`* code.  
> We adapted its training pipeline and configs for SkipV1Former.  
> Please also see `THIRD_PARTY_NOTICES.md` in the repo root for license details.

---

## 1. Environment

### Option A (recommended): install PyTorch by platform first
```bash
# Choose the right command from https://pytorch.org/get-started/locally/
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Then install the rest:
pip install -r requirements.txt

# (Optional) Install the LM Evaluation Harness for automatic benchmark tasks
pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"

Running training is done by executing ./main.py. The config arguments can be seen in config/base.py.
 
### Additional notes on dependencies

- The `requirements.txt` in this folder includes core Python packages used by the experiments. We also rely on `numpy` data processing; it is included in `requirements.txt`.
- `seaborn` is an optional plotting dependency used only by `main_post*.py`. If you plan to run the plotting scripts, install it separately:

```bash
pip install seaborn
```

## Data paths

- The dataset preparation scripts will by default generate binary files at:
  `GPT_experiments/data/datasets/openwebtext2/{train.bin,val.bin}` when you run the dataset preparation utilities (see `data/prepare_*` or `data/openwebtext2.py`).
- Alternatively the code can use the Hugging Face datasets cache. To use HF cache, set these environment variables before running scripts:

```bash
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
```

## One-line reproduction

Run a full experiment (training) with a single command example:

```bash
python main.py --dataset owt2 --seq_len 1024 \
  --model skipv1 --batch_size 30 --acc_steps 4 --iterations 40000 --lr 1e-3
```

## Quick evaluation

Install the LM Evaluation Harness and inspect the help for the evaluation script:

```bash
pip install "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness"
python run_lm_eval.py --help
```

## License note

This subdirectory follows the repository root LICENSE. See the project root for the canonical license file (Apache-2.0 by default in this repo).