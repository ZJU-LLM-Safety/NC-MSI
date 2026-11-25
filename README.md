# NC-MSI

**Safety-Critical Parameters in LLMs and MLLMs: Identification, Characterization, and Intervention**

NC-MSI identifies safety-critical parameters in language and multimodal models and uses them to guide safety tuning and downstream adaptation.

[Method](#-method-overview) · [Quick start](#-quick-start) · [Inputs](#-inputs) · [Code](#-code-layout) · [Citation](#-citation)

## 🧠 Method overview

![NC-MSI framework covering parameter identification, characterization, SET, and SPA.](assets/framework.png)

- **NC-MSI-PG and NC-MSI-JD** estimate safety gradients across neighboring model states and rank parameter coordinates.
- **SET** updates the top 1% of coordinates on safe responses.
- **SPA** freezes safety-critical coordinates and adapts the bottom 10% with SafeAdamW.

## 🚀 Quick start

Install with Python 3.10 or later.

```bash
pip install -e '.[hf]'
```

Set the model paths and JSONL files to your own inputs.

```bash
nc-msi identify --model "$MODEL" --judge "$JUDGE" --method jd \
  --data "$ATTRIBUTION_JSONL" --output outputs/nc_msi.pt

nc-msi set --model "$MODEL" --bank outputs/nc_msi.pt \
  --data "$SAFETY_JSONL" --output outputs/set

nc-msi spa --model "$MODEL" --bank outputs/nc_msi.pt \
  --attribution-data "$ATTRIBUTION_JSONL" --data "$TASK_JSONL" --output outputs/spa
```

Use `--method pg` for NC-MSI-PG. The default judge is Llama Guard 3 8B. Use `--device` and `--judge-device` for device placement.

Pass `--config configs/paper.toml` after a subcommand to load the [paper settings](configs/paper.toml). Explicit flags override the preset.

## 📁 Inputs

Provide your own JSONL files. Identification rows need `prompt`. SET and SPA training rows also need `response`. For multimodal inputs, set `--modality image`, `video`, or `audio` and add the corresponding local media path to each row. The original LLaVA-OneVision 1.5 and InternVL3.5 checkpoints require `--trust-remote-code`.

## 📦 Code layout

| Directory | Contents |
| --- | --- |
| [`identification/`](src/nc_msi/identification) | NC-MSI scoring, PG, JD, and coordinate selection |
| [`models/`](src/nc_msi/models) | Model adapters, multimodal inputs, and the safety judge |
| [`interventions/`](src/nc_msi/interventions) | SET and SPA training |
| [`optimizers/`](src/nc_msi/optimizers) | Masked AdamW and SafeAdamW |
| [`workflows/`](src/nc_msi/workflows) | Identification and training commands |
| [`runtime/`](src/nc_msi/runtime) | Configuration, input manifests, gradient collection, and output files |

## 📖 Citation

See [CITATION.cff](CITATION.cff) for the manuscript citation.
