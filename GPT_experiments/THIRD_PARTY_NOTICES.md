# Third-Party Notices (GPT_experiments)

This subproject adapts code from the following open-source projects:

- **DenseFormer** — https://github.com/epfml/DenseFormer
  - License: Apache License 2.0
  - Usage: training pipeline, data loading, distributed utilities, caches, positional
    encoders and the DenseFormer baseline (`models/denseformer.py`).

- **ResFormer / Value Residual Learning** — https://github.com/Zhou-Zhou-zz/ResFormer
  - Usage: the ResFormer baseline in `models/resformer.py` is adapted from this work.
    Please refer to the original repository for its license terms.

All other model files (`skipv1former.py`, `skipv1.py`, `skipv2former.py`,
`skipkv1former.py`, `skip_yoco.py`, `yoco.py`, `cla.py`, `base_gqa.py`, `skip_gqa.py`,
`base_mla.py`, `skip_mla.py`, `base_llama.py`, `skip_llama.py`) and
`checkpoint_converting_gpt2.py` are part of SkipV1Former and are released under the
repository's Apache 2.0 license. See the repository root `LICENSE`.
