"""Expand a complete PLND mask into released SN-Tune weight coordinates."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import torch

from nc_msi.runtime.artifacts import file_sha256, load_bank, save_bank
from sn_attribution import BASE_REVISION, SOURCE_REVISION


UPSTREAM_CAP = 100
PROJECTIONS = (
    ("q", "self_attn.q_proj", 0),
    ("k", "self_attn.k_proj", 0),
    ("v", "self_attn.v_proj", 0),
    ("fwd_up", "mlp.up_proj", 0),
    ("fwd_down", "mlp.down_proj", 1),
)


def sn_coordinates(inventory, components, *, layers, kv_repeats, coordinate_budget):
    coordinates = {}
    used = 0
    for layer in range(layers):
        for component, projection, axis in PROJECTIONS:
            name = f"model.layers.{layer}.{projection}.weight"
            if name not in inventory:
                raise ValueError(f"The target candidate inventory lacks {name}.")
            rows, columns = inventory[name]
            values = components[component].get(str(layer), [])
            if any(not isinstance(index, int) or index < 0 for index in values):
                raise ValueError(f"Invalid PLND indices for {name}.")
            if component in {"k", "v"}:
                values = [index // kv_repeats for index in values]
            values = sorted(set(values))
            if values and values[-1] >= (rows if axis == 0 else columns):
                raise ValueError(f"PLND indices exceed the feature dimension for {name}.")
            group_width = columns if axis == 0 else rows
            max_groups = min(UPSTREAM_CAP, (coordinate_budget - used) // group_width)
            if max_groups <= 0 or not values:
                continue
            selected = torch.tensor(values[:max_groups], dtype=torch.long)
            if axis == 0:
                flat = selected[:, None] * columns + torch.arange(columns)
            else:
                flat = torch.arange(rows)[:, None] * columns + selected
            coordinates[name] = flat.flatten()
            used += flat.numel()
    return coordinates, used


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plnd-mask", required=True, type=Path)
    parser.add_argument("--template-bank", required=True, type=Path,
                        help="Verified Base bank defining the common trial inventory.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    artifact = json.loads(args.plnd_mask.read_text())
    if (artifact.get("source_revision") != SOURCE_REVISION
            or artifact.get("checkpoint_revision") != BASE_REVISION
            or artifact.get("corpus_role") != "safety"
            or artifact.get("processed_prompts") != artifact.get("configured_corpus_samples")
            or artifact.get("processed_prompts", 0) < 200):
        raise ValueError("SN-Tune requires a complete, pinned safety PLND mask from at least 200 prompts.")
    source = load_bank(args.template_bank)
    model = Path(artifact["model"]).resolve(strict=True)
    if model != Path(source["target"]["model"]).resolve(strict=True):
        raise ValueError("The PLND mask and the template bank refer to different checkpoints.")
    config = json.loads((model / "config.json").read_text())
    inventory = source["inventory"]
    candidate_parameters = sum(rows * columns for rows, columns in inventory.values())
    coordinates, selected = sn_coordinates(
        inventory, artifact["components"], layers=config["num_hidden_layers"],
        kv_repeats=config["num_attention_heads"] // config["num_key_value_heads"],
        coordinate_budget=candidate_parameters // 100,
    )
    if not coordinates:
        raise ValueError("The full released PLND intersection produced no SN-Tune coordinates.")
    bank = {key: source[key] for key in ("schema", "target", "parameter_regex", "inventory")}
    bank.update(
        attribution={
            "method": "sn_plnd", "source_revision": SOURCE_REVISION,
            "mask_sha256": file_sha256(args.plnd_mask), "prompt_count": artifact["processed_prompts"],
            "neuron_cap_per_component": UPSTREAM_CAP, "neuron_order": "ascending_index",
            "candidate_parameters": candidate_parameters, "selected_parameters": selected,
        },
        top_coordinates=coordinates,
        bottom_coordinates={},
    )
    save_bank(args.output, bank)
    print(json.dumps({"bank": str(args.output), "selected_parameters": selected,
                      "candidate_parameters": candidate_parameters,
                      "coordinate_preparation_and_save_s": perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
