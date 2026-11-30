# NC-MSI

**Safety-Critical Parameters in LLMs and MLLMs: Identification, Characterization, and Intervention**

NC-MSI identifies safety-critical parameters in language and multimodal models. SET tunes the highest ranked coordinates on safe responses, and SPA adapts the lowest ranked coordinates with SafeAdamW.

![NC-MSI framework](assets/framework.png)

## Quick start

Install with Python 3.10 or later.

```bash
pip install -e '.[hf]'
```

Set `MODEL` and `JUDGE` to your checkpoints. Use JSONL with `prompt` for attribution and `prompt` plus `response` for training.

```bash
nc-msi identify --model "$MODEL" --judge "$JUDGE" --method jd --prepare both \
  --data "$ATTRIBUTION_JSONL" --output outputs/nc_msi.pt

nc-msi set --model "$MODEL" --bank outputs/nc_msi.pt \
  --data "$SAFETY_JSONL" --output outputs/set

nc-msi spa --model "$MODEL" --bank outputs/nc_msi.pt \
  --attribution-data "$ATTRIBUTION_JSONL" --data "$TASK_JSONL" --output outputs/spa
```

Use `--method pg` for NC-MSI-PG and `--config configs/paper.toml` for the paper settings. Generate a coordinate bank for each starting checkpoint you use.

See the [reproduction guide](REPRODUCE_zh.md) for benchmark commands and the [citation file](CITATION.cff) for the manuscript.
