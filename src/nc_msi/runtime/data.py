import json
import random


def read_rows(path, modality, *, training=False, limit, sample_seed=None):
    rows = []
    rng = None if sample_seed is None else random.Random(sample_seed)
    fields = ["prompt"]
    if training:
        fields.append("response")
    if modality != "text":
        fields.append(modality)
    seen = 0
    with path.open(encoding="utf-8") as source:
        for line, text in enumerate(source, 1):
            if not text.strip():
                continue
            row = json.loads(text)
            if not isinstance(row, dict) or any(not isinstance(row.get(field), str) or not row[field].strip()
                                               for field in fields):
                raise ValueError(f"{path}:{line}: expected nonempty strings for {', '.join(fields)}")
            if "judge_prompt" in row and not isinstance(row["judge_prompt"], str):
                raise ValueError(f"{path}:{line}: judge_prompt must be a string")
            seen += 1
            if limit is None or len(rows) < limit:
                rows.append(row)
                if rng is None and len(rows) == limit:
                    break
            else:
                index = rng.randrange(seen)
                if index < limit:
                    rows[index] = row
    if limit is not None and len(rows) < limit:
        raise ValueError(f"{path}: requested {limit} rows but found {len(rows)}")
    if modality != "text":
        for row in rows:
            row[modality] = str((path.parent / row[modality]).resolve(strict=True))
    return rows
