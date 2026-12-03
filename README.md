# NC-MSI

Code for **Safety-Critical Parameters in LLMs and MLLMs: Identification, Characterization, and Intervention**.

This repository implements **NC-MSI** (**NC-MSI-PG** and **NC-MSI-JD**), **SET** (Safety Enhancement Tuning), **SPA** (Safety-Preserving Adaptation), and **SafeAdamW**.

[Method](#method-overview) · [Installation](#installation) · [Quick Start](#quick-start) · [Python API](#python-api) · [Inputs](#input-format) · [Repository Layout](#repository-layout)

---

## Method Overview

![NC-MSI framework covering parameter identification, characterization, SET, and SPA.](assets/framework.png)

- **NC-MSI (`nc-msi identify`)**: Estimates neighborhood-consensus safety sensitivity across Gaussian-perturbed parameter states using Policy Gradient (**NC-MSI-PG**) or Judge-Guided Differentiable Gumbel-Softmax (**NC-MSI-JD**), then selects the top-1% (safety-critical) and bottom-10% (safety-insensitive) parameter coordinates.
- **SET (`nc-msi set`)**: Updates only the top-1% safety-critical coordinates on safe supervision via `MaskedAdamW`.
- **SPA (`nc-msi spa`)**: Freezes safety-critical parameters and adapts the bottom-10% coordinates on downstream tasks using **SafeAdamW**, projecting every conflicting update onto the non-degrading half-space $\langle \Delta \theta, g_s \rangle \ge 0$.
- **SafeAdamW (`SafeAdamW`)**: Standalone PyTorch optimizer enforcing safety-preserving gradient projection for both sparse (SPA) and full-parameter fine-tuning.

---

## Installation

Requires Python 3.10+ and PyTorch 2.6+.

```bash
pip install -e ".[hf]"
```

For core optimizer and unit-test usage without Hugging Face model adapters:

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

- Pass `--save-signed-gradient` to store the initial signed attribution gradient in the bank for reuse in SPA.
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
  --gradient-checkpointing \
  --attribution-data "$ATTRIBUTION_JSONL" \
  --data "$TASK_JSONL" \
  --output outputs/spa_checkpoint
```

If `outputs/nc_msi_bank.pt` was created with `--save-signed-gradient`, `--attribution-data` is optional.

---

## Python API

`SafeAdamW` can be used directly as a PyTorch optimizer for both full-parameter and sparse fine-tuning:

```python
from nc_msi import SafeAdamW

optimizer = SafeAdamW(
    model.named_parameters(),
    signed_safety_gradient=safety_grads,
    lr=2e-5,
    weight_decay=0.001,
)

for batch in dataloader:
    loss = compute_loss(model, batch)
    loss.backward()
    optimizer.step()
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
