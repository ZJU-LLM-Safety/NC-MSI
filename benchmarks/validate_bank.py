"""Validate attribution provenance, archival tensors and selected coordinates."""

import argparse
import json
import math
from pathlib import Path
import tomllib

import torch

from nc_msi.runtime.artifacts import file_sha256, load_bank


def validate(bank, model, judge, data, config):
    if Path(bank["target"]["model"]).resolve() != model.resolve():
        raise ValueError("The bank belongs to a different checkpoint.")
    if Path(bank["judge"]).resolve() != judge.resolve():
        raise ValueError("The bank used a different safety judge.")
    if bank["attribution_data_sha256"] != file_sha256(data):
        raise ValueError("The attribution data checksum differs.")
    actual_settings = bank["attribution"]
    if any(config[key] != actual_settings[key] for key in actual_settings):
        raise ValueError("The bank does not use the paper attribution settings.")

    inventory = bank["inventory"]
    scores = bank["scores"]
    gradients = bank["signed_mean_gradient"]
    scales = bank["tensor_stds"]
    if inventory.keys() != scores.keys() or inventory.keys() != gradients.keys() or inventory.keys() != scales.keys():
        raise ValueError("The dense archive differs from the bank's parameter inventory.")
    for name, shape in inventory.items():
        score, gradient = scores[name], gradients[name]
        if list(score.shape) != shape or list(gradient.shape) != shape:
            raise ValueError(f"{name}: mismatched dense tensor shape")
        stride = max(1, score.numel() // 257)
        expected = gradient.view(-1)[::stride].mul(scales[name]).abs_()
        if not torch.isfinite(expected).all() or not torch.equal(score.view(-1)[::stride], expected):
            raise ValueError(f"{name}: dense score sample does not match the signed gradient")

    total = sum(math.prod(shape) for shape in inventory.values())
    selections = (bank["top_coordinates"], bank["bottom_coordinates"])
    counts = [sum(indices.numel() for indices in selected.values()) for selected in selections]
    if counts != [math.floor(total * config[key]) for key in ("set_ratio", "spa_ratio")]:
        raise ValueError("Incorrect SET/SPA coordinate counts.")
    for selected in selections:
        for name, indices in selected.items():
            if (indices.ndim != 1 or indices.dtype != torch.int64 or not indices.numel()
                    or int(indices[0]) < 0 or int(indices[-1]) >= math.prod(inventory[name])):
                raise ValueError(f"{name}: invalid coordinates")
            for part in (indices[1:] <= indices[:-1]).split(1 << 20):
                if part.any():
                    raise ValueError(f"{name}: coordinates must be sorted and unique.")
    top, bottom = selections
    for name in top.keys() & bottom.keys():
        for part in top[name].split(1 << 20):
            positions = torch.searchsorted(bottom[name], part)
            existing = positions < bottom[name].numel()
            if (bottom[name][positions[existing]] == part[existing]).any():
                raise ValueError(f"{name}: SET and SPA overlap.")
    return total, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank", "model", "judge", "data", "config"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    config = tomllib.loads(args.config.read_text())["identify"]
    total, counts = validate(load_bank(args.bank), args.model, args.judge, args.data, config)
    print(json.dumps({"validated": True, "scored": total, "set": counts[0], "spa": counts[1],
                      "archive_bytes": args.bank.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
