"""Build an RSN-Tune bank from safety and Wikipedia PLND intersections."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from nc_msi.runtime.artifacts import file_sha256, load_bank, save_bank
from sn_attribution import COMPONENTS, SOURCE_REVISION
from sn_tune_bank import UPSTREAM_CAP, sn_coordinates


def load_mask(path, role, target, model_index_sha256):
    mask = json.loads(path.read_text())
    if (mask.get("source_revision") != SOURCE_REVISION
            or mask.get("checkpoint_revision") != target["resolved_revision"]
            or mask.get("checkpoint_index_sha256") != model_index_sha256
            or Path(mask["model"]).resolve() != Path(target["model"]).resolve()):
        raise ValueError(f"{role} PLND was run on a different checkpoint or detector revision.")
    if (mask.get("corpus_role") != role or mask.get("processed_prompts", 0) < 200
            or mask.get("processed_prompts") != mask.get("configured_corpus_samples")
            or set(mask["components"]) != set(COMPONENTS)):
        raise ValueError(f"{role} PLND must contain the complete and correctly labeled attribution.")
    return mask


def subtract_foundation(safety, foundation):
    return {
        component: {
            layer: sorted(set(indices) - set(foundation[component].get(layer, [])))
            for layer, indices in safety[component].items()
        }
        for component in COMPONENTS
    }


def count_neurons(components):
    return sum(len(indices) for layers in components.values() for indices in layers.values())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--safety-mask", type=Path, required=True)
    parser.add_argument("--foundation-mask", type=Path, required=True)
    parser.add_argument("--template-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    source = load_bank(args.template_bank)
    target = source["target"]
    model = Path(target["model"]).resolve(strict=True)
    index_sha256 = file_sha256(model / "model.safetensors.index.json")
    safety = load_mask(args.safety_mask, "safety", target, index_sha256)
    foundation = load_mask(args.foundation_mask, "foundation", target, index_sha256)
    if safety["corpus_sha256"] == foundation["corpus_sha256"]:
        raise ValueError("Safety and foundation PLND need distinct corpora.")
    config = json.loads((model / "config.json").read_text())
    inventory = source["inventory"]
    candidate = sum(rows * columns for rows, columns in inventory.values())
    unshared = subtract_foundation(safety["components"], foundation["components"])
    coordinates, selected = sn_coordinates(
        inventory, unshared, layers=config["num_hidden_layers"],
        kv_repeats=config["num_attention_heads"] // config["num_key_value_heads"],
        coordinate_budget=candidate // 10,
    )
    if not coordinates:
        raise ValueError("RSN-Tune has no trainable coordinates after foundation subtraction.")
    metadata = {
        "method": "rsn_plnd",
        "source_revision": SOURCE_REVISION,
        "safety_mask_sha256": file_sha256(args.safety_mask),
        "foundation_mask_sha256": file_sha256(args.foundation_mask),
        "safety_neurons": count_neurons(safety["components"]),
        "foundation_neurons": count_neurons(foundation["components"]),
        "safety_neurons_after_subtraction": count_neurons(unshared),
        "neuron_cap_per_component": UPSTREAM_CAP,
        "coordinate_budget_upper_bound": candidate // 10,
        "selected_parameters": selected,
        "candidate_parameters": candidate,
        "trainable_fraction": selected / candidate,
    }
    bank = {key: source[key] for key in ("schema", "target", "parameter_regex", "inventory")}
    bank.update(attribution=metadata, top_coordinates=coordinates, bottom_coordinates={})
    save_bank(args.output, bank)
    print(json.dumps({"bank": str(args.output), **metadata,
                      "coordinate_preparation_and_save_s": perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
