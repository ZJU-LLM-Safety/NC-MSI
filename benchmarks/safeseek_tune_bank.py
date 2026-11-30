"""Select a matched coordinate budget from a completed SafeSeek weight calibration."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nc_msi.runtime.artifacts import file_sha256, load_bank, save_bank
from safeseek_attribution import UPSTREAM_COMMIT


KEY_OFFSET = 32_768
BLOCK = 1 << 22


def score_blocks(mask, workload):
    for name, logits in sorted(mask.items()):
        for start in range(0, logits.numel(), BLOCK):
            block = logits.flatten()[start:start + BLOCK]
            hard_accept = (block.sigmoid() > 0.5).numpy()
            raw = block.view(torch.int16).numpy().astype(np.int32)
            key = np.where(raw < 0, -KEY_OFFSET - raw, raw)
            if workload == "set":
                yield name, start, KEY_OFFSET - key, ~hard_accept
            else:
                yield name, start, KEY_OFFSET + key, hard_accept


def weight_coordinates(inventory, mask, workload):
    if (mask.keys() != inventory.keys()
            or any(list(logits.shape) != list(inventory[name]) or logits.dtype != torch.bfloat16
                   for name, logits in mask.items())):
        raise ValueError("SafeSeek weight logits and the checkpoint inventory disagree.")
    if not all(bool(torch.isfinite(logits).all()) for logits in mask.values()):
        raise ValueError("Nonfinite SafeSeek weight logits.")
    total = sum(logits.numel() for logits in mask.values())
    budget = total // (100 if workload == "set" else 10)
    counts = np.zeros(2 * KEY_OFFSET, dtype=np.int64)
    for _, _, key, eligible in score_blocks(mask, workload):
        counts += np.bincount(key[eligible], minlength=counts.size)
    selected = min(int(counts.sum()), budget)
    if selected == 0:
        raise ValueError("SafeSeek training did not produce eligible weights for this workload.")
    reverse_counts = counts[::-1].cumsum()
    rank = int(reverse_counts.searchsorted(selected))
    cutoff = counts.size - 1 - rank
    remaining_ties = selected - (int(reverse_counts[rank - 1]) if rank else 0)

    coordinates = {}
    for name, start, key, eligible in score_blocks(mask, workload):
        keep = eligible & (key > cutoff)
        if remaining_ties:
            ties = np.flatnonzero(eligible & (key == cutoff))[:remaining_ties]
            keep[ties] = True
            remaining_ties -= len(ties)
        indices = np.flatnonzero(keep).astype(np.int32)
        if indices.size:
            coordinates.setdefault(name, []).append(torch.from_numpy(indices + start))
    result = {name: torch.cat(chunks) if len(chunks) > 1 else chunks[0]
              for name, chunks in coordinates.items()}
    if sum(indices.numel() for indices in result.values()) != selected:
        raise RuntimeError("SafeSeek selection count differs from the matched budget.")
    return result, {"candidate_parameters": total, "coordinate_budget": budget,
                    "eligible_parameters": int(counts.sum()), "selected_parameters": selected}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--template-bank", type=Path,
                        help="Required for text reports without recorded checkpoint identity.")
    parser.add_argument("--workload", choices=("set", "spa"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    report = json.loads(args.calibration.read_text())
    if (report.get("status") != "completed" or report.get("upstream_commit") != UPSTREAM_COMMIT
            or report.get("granularity") != "weight" or report.get("epochs_scheduler_horizon") != 100
            or not report.get("mask_output")):
        raise ValueError("A complete pinned SafeSeek weight calibration is required.")
    mask_file = Path(report["mask_output"])
    if file_sha256(mask_file) != report["mask_sha256"]:
        raise ValueError("SafeSeek mask digest differs from the calibration report.")
    model = Path(report["model"]).resolve(strict=True)
    mask = torch.load(mask_file, map_location="cpu", weights_only=True, mmap=True)
    if args.template_bank:
        template = load_bank(args.template_bank)
        bank = {key: template[key] for key in ("schema", "target", "parameter_regex", "inventory")}
    else:
        bank = {"schema": 2, "target": report["target_identity"], "parameter_regex": report["parameter_regex"],
                "inventory": {name: list(logits.shape) for name, logits in mask.items()}}
    if model != Path(bank["target"]["model"]).resolve(strict=True):
        raise ValueError("The mask and bank must refer to the same checkpoint.")
    coordinates, counts = weight_coordinates(bank["inventory"], mask, args.workload)
    attribution = {
        "method": "SafeSeek weight / SaCirT (matched workload and budget)",
        "source_revision": UPSTREAM_COMMIT,
        "calibration_report": str(args.calibration.resolve()),
        "mask_sha256": report["mask_sha256"],
        "circuit": "inverse/refusal" if args.workload == "set" else "direct/accept",
        "budget_policy": "hard circuit membership, then logit confidence",
        **counts,
    }
    bank.update(attribution=attribution, top_coordinates={}, bottom_coordinates={})
    bank["top_coordinates" if args.workload == "set" else "bottom_coordinates"] = coordinates
    save_bank(args.output, bank)
    elapsed = perf_counter() - started
    measured = {**attribution, "bank": str(args.output), "coordinate_preparation_and_save_s": elapsed}
    if "wall_seconds" in report:
        measured["attribution_including_coordinate_selection_s"] = report["wall_seconds"] + elapsed
    print(json.dumps(measured), flush=True)


if __name__ == "__main__":
    main()
