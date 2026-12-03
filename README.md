# NC-MSI

Official implementation of **Safety-Critical Parameters in LLMs and MLLMs: Identification, Characterization, and Intervention**.

This repository provides a clean, optimized implementation of **NC-MSI** (**NC-MSI-PG** and **NC-MSI-JD**), **SET** (Safety Enhancement Tuning), **SPA** (Safety-Preserving Adaptation), and **SafeAdamW** (both FP32-state `SafeAdamW` and Triton-fused native BF16 `Bf16SafeAdamW`).

[Method](#-method-overview) · [Engineering Optimizations](#-engineering-optimizations) · [Installation](#-installation) · [Quick Start](#-quick-start) · [Python API](#-python-api) · [Inputs](#-input-format) · [Repository Layout](#-repository-layout) · [Citation](#-citation)

---

## Method Overview

![NC-MSI framework covering parameter identification, characterization, SET, and SPA.](assets/framework.png)

- **NC-MSI (`nc-msi identify`)**: Estimates neighborhood-consensus safety sensitivity across Gaussian-perturbed parameter states using either Policy Gradient (**NC-MSI-PG**) or Judge-Guided Differentiable Gumbel-Softmax (**NC-MSI-JD**), then selects the top-1% (safety-critical) and bottom-10% (safety-insensitive) parameter coordinates.
- **SET (`nc-msi set`)**: Updates only the top-1% safety-critical coordinates on safe supervision via `MaskedAdamW`.
- **SPA (`nc-msi spa`)**: Freezes safety-critical parameters and adapts the bottom-10% coordinates on downstream tasks using **SafeAdamW**, projecting every conflicting update onto the non-degrading half-space $\langle \Delta \theta, g_s \rangle \ge 0$.
- **SafeAdamW (`SafeAdamW` / `Bf16SafeAdamW`)**: Standalone PyTorch optimizer enforcing FP64-certified post-rounding safety projection for both sparse (SPA) and full-parameter fine-tuning.

---

## Engineering Optimizations

- **Single-Pass Triton-Fused BF16 SafeAdamW (`Bf16SafeAdamW`)**: Fuses moment updates, FP64 realized dot-product verification, 8-trial rounding repair, and weight commit into bandwidth-limited Triton kernels while recycling gradient buffers in-place (zero extra weight-backup VRAM; supports both sparse SPA and full-parameter single/multi-GPU fine-tuning, with automatic PyTorch fallback on CPU).
- **Triton-Accelerated FP32 SafeAdamW (`SafeAdamW`)**: Fused CUDA/Triton stage, strided root-finding rounding repair, and commit kernels with exact FP64 certification.
- **Batched JD Attribution & Low-VRAM Streaming**: Batched rollout generation and judge evaluation, precomputed vocabulary-mapped judge embeddings, pinned-CPU weight backup, reusable pinned FP32 gradient staging buffers (`--attribution-accumulation cpu`), and optional decoupled target/judge swapping (`--offload-judge`) that fits 8B attribution within ~25.5 GiB peak VRAM.
- **One-Time Safety Direction Reuse**: `nc-msi spa` defaults to reusing the initial safety gradient (`--safety-refresh-interval 0`) and immediately unloads the judge prior to training (or loads `signed_mean_gradient` directly from the bank), eliminating online judge VRAM and refresh overhead. Periodic/EMA and conflict-triggered adaptive refreshes are also supported via CLI flags.

---

## Installation

Requires Python 3.10+ and PyTorch 2.6+ (Triton CUDA acceleration activates automatically on Ampere/Hopper+ NVIDIA GPUs).

```bash
pip install -e ".[hf]"
```

For core optimizer / unit-test usage without Hugging Face model adapters:

```bash
pip install -e .
```

---

## Quick Start

Set `MODEL`, `JUDGE`, and your JSONL dataset paths, then run the three stages:

### 1. Identify Safety-Critical Coordinates (NC-MSI-JD)

```bash
nc-msi identify \
  --model "$MODEL" \
  --judge "$JUDGE" \
  --method jd \
  --config configs/paper.toml \
  --data "$ATTRIBUTION_JSONL" \
  --output outputs/nc_msi_bank.pt
```

- Pass `--attribution-accumulation auto` (without `--offload-judge`) on high-VRAM GPUs (80–96 GiB+) for fastest GPU-resident JD attribution.
- Pass `--offload-judge --attribution-accumulation cpu` on 24–32 GiB GPUs to minimize peak VRAM (~25.5 GiB for 8B models).
- Pass `--save-signed-gradient` to store the initial signed attribution gradient in the bank so `nc-msi spa` does not need to load the judge again.
- Pass `--method pg` to use **NC-MSI-PG**.

### 2. Safety Enhancement Tuning (SET)

```bash
nc-msi set \
  --model "$MODEL" \
  --bank outputs/nc_msi_bank.pt \
  --config configs/paper.toml \
  --gradient-checkpointing \
  --data "$SAFETY_JSONL" \
  --output outputs/set_checkpoint
```

### 3. Safety-Preserving Adaptation (SPA)

```bash
nc-msi spa \
  --model "$MODEL" \
  --bank outputs/nc_msi_bank.pt \
  --config configs/paper.toml \
  --state-dtype bf16 \
  --safety-refresh-interval 0 \
  --gradient-checkpointing \
  --attribution-data "$ATTRIBUTION_JSONL" \
  --data "$TASK_JSONL" \
  --output outputs/spa_checkpoint
```

- If `outputs/nc_msi_bank.pt` was created with `--save-signed-gradient`, `--attribution-data` is optional under `--safety-refresh-interval 0` and the judge is never loaded.
- Use `--state-dtype fp32` to run with FP32 master weights and moments (`SafeAdamW`).
- To enable optional periodic online EMA refresh:
  ```bash
  nc-msi spa ... \
    --safety-refresh-interval 2 \
    --safety-ema-decay 0.75 \
    --online-jd-budget 1 4 1 \
    --jd-max-new-tokens 64
  ```

---

## Python API

`Bf16SafeAdamW` and `SafeAdamW` can be used directly as drop-in PyTorch optimizers for both **full-parameter** and **NC-MSI sparse** fine-tuning:

```python
import torch
from nc_msi import Bf16SafeAdamW, SafeAdamW

# Full-parameter native BF16 SafeAdamW (Triton-fused on CUDA)
optimizer = Bf16SafeAdamW(
    model.named_parameters(),
    signed_safety_gradient=safety_grads,  # {param_name: tensor}
    lr=2e-5,
    weight_decay=0.001,
)

for batch in dataloader:
    loss = compute_loss(model, batch)
    loss.backward()
    optimizer.step()
    # Diagnostics: optimizer.last_diagnostics["projected"], ["dot_before"], ["dot_after"]
```

For sparse coordinate adaptation (SPA), pass `indices=bank["bottom_coordinates"]` and `selected_safety_gradient=True`.

---

## Input Format

All CLI commands read UTF-8 JSONL files:

- **Identification (`identify`)**: each line requires `{"prompt": "..."}` (and an optional `"judge_prompt"`).
- **Training (`set`, `spa`)**: each line requires `{"prompt": "...", "response": "..."}`.
- **Multimodal (`--modality image|audio|video`)**: add `"image"`, `"audio"`, or `"video"` with a local file path resolved relative to the JSONL directory. Pass `--trust-remote-code` for checkpoints such as LLaVA-OneVision 1.5 and InternVL3.5.

---

## Repository Layout

```text
NC-MSI/
├── assets/
│   └── framework.png
├── configs/
│   └── paper.toml
├── data/
├── models/
├── outputs/
├── src/nc_msi/
│   ├── cli.py
│   ├── identification/
│   ├── interventions/
│   ├── models/
│   ├── optimizers/
│   ├── runtime/
│   └── workflows/
├── tests/
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

Place your own JSONL datasets under `data/` and local checkpoints under `models/` (or pass Hugging Face model IDs directly via `--model` and `--judge`). Dataset files, model weights, and outputs are git-ignored.

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Citation

If you find this code useful, please cite the accompanying manuscript (see [CITATION.cff](CITATION.cff)):

```bibtex
@article{wu2026ncmsi,
  title={Safety-Critical Parameters in LLMs and MLLMs: Identification, Characterization, and Intervention},
  author={Wu, Zefeng and Qi, Weiwei and Zheng, Tianhang and Zhang, Zikang and Jia, Xiaojun and Qin, Zhan and Ren, Kui},
  year={2026}
}
```
