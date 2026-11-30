"""Profile the IBM SafeLoRA post-training projection on a saved PEFT adapter."""

from argparse import ArgumentParser
from contextlib import nullcontext
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from metrics import GpuPeak, cuda_peaks, write_report


UPSTREAM = "https://github.com/IBM/SafeLoRA/blob/main/model.py"
WEIGHT_FILE = "adapter_model.safetensors"


class Checkpoint:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        config = json.loads((self.root / "config.json").read_text())
        self.architecture = {field: config.get(field) for field in (
            "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads",
        )}
        index = self.root / "model.safetensors.index.json"
        if index.is_file():
            self.shards = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.root / "model.safetensors", framework="pt") as model:
                self.shards = dict.fromkeys(model.keys(), "model.safetensors")
        for shard in set(self.shards.values()):
            if Path(shard).name != shard or not (self.root / shard).is_file():
                raise ValueError(f"Missing or invalid safetensors shard in {self.root}: {shard}")

    def tensor(self, name):
        if name not in self.shards:
            raise ValueError(f"Projection weight {name} is missing from {self.root}.")
        with safe_open(self.root / self.shards[name], framework="pt") as model:
            return model.get_tensor(name)


def lora_pairs(weights):
    suffix_a = ".lora_A.weight"
    suffix_b = ".lora_B.weight"
    prefix = "base_model.model."
    a_names = {name.removesuffix(suffix_a) for name in weights if name.endswith(suffix_a)}
    b_names = {name.removesuffix(suffix_b) for name in weights if name.endswith(suffix_b)}
    if not a_names or a_names != b_names or any(not name.startswith(prefix) for name in a_names):
        raise ValueError("The PEFT adapter does not have matching linear LoRA A/B pairs.")
    for name in sorted(a_names):
        yield name.removeprefix(prefix) + ".weight", name + suffix_a, name + suffix_b


@torch.no_grad()
def projected_pair(delta, lora_a, lora_b):
    """Use the released SafeLoRA formula and rounded cosine decision statistic."""
    norm = torch.linalg.vector_norm(delta)
    if not bool(torch.isfinite(norm)):
        raise ValueError("Nonfinite base/aligned weight difference.")
    if not bool(norm > 0):
        return None, None
    aligned_projection = (delta @ delta.T) / norm
    projected_b = aligned_projection @ lora_b
    projected_update = (projected_b @ lora_a).flatten()
    original_update = (lora_b @ lora_a).flatten()
    if not bool(torch.linalg.vector_norm(original_update) > 0):
        return None, None
    score = float(torch.nn.functional.cosine_similarity(projected_update, original_update, dim=0))
    if not math.isfinite(score) or not bool(torch.isfinite(projected_b).all()):
        raise ValueError("SafeLoRA projection produced a nonfinite result.")
    return projected_b, float(np.round(score, 5))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def project(base, aligned, adapter, device, *, threshold=None, num_proj_layers=10):
    if base.root == aligned.root or base.architecture != aligned.architecture:
        raise ValueError("Supply the matching Base and aligned checkpoints as separate paths.")
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("use_dora"):
        raise ValueError("SafeLoRA requires a standard PEFT LoRA adapter.")
    adapter_base_name = config.get("base_model_name_or_path")
    adapter_base = Path(adapter_base_name) if adapter_base_name else None
    if adapter_base is not None and adapter_base.is_dir() and adapter_base.resolve() != aligned.root:
        raise ValueError("The adapter was trained on a different aligned checkpoint.")
    weights = load_file(adapter / WEIGHT_FILE, device="cpu")
    preparation = projection = 0.0
    projected = {}
    scores = {}
    skipped = []
    for model_name, a_name, b_name in lora_pairs(weights):
        started = perf_counter()
        base_weight, aligned_weight = base.tensor(model_name), aligned.tensor(model_name)
        a, b = weights[a_name], weights[b_name]
        if (base_weight.shape != aligned_weight.shape or a.ndim != 2 or b.ndim != 2
                or a.shape[0] != b.shape[1] or aligned_weight.shape != (b.shape[0], a.shape[1])):
            raise ValueError(f"Incompatible Base, aligned and LoRA shapes for {model_name}.")
        delta = aligned_weight.to(device, dtype=torch.float32)
        delta = delta - base_weight.to(device, dtype=torch.float32)
        a_device, b_device = a.to(device, dtype=torch.float32), b.to(device, dtype=torch.float32)
        synchronize(device)
        preparation += perf_counter() - started

        started = perf_counter()
        new_b, score = projected_pair(delta, a_device, b_device)
        if new_b is None:
            skipped.append(model_name)
        else:
            candidate = new_b.to(device="cpu", dtype=b.dtype)
            if not bool(torch.isfinite(candidate).all()):
                raise ValueError(f"SafeLoRA projection overflows the adapter dtype for {model_name}.")
            projected[b_name] = candidate
            scores[b_name] = score
        synchronize(device)
        projection += perf_counter() - started
        del delta, a_device, b_device, new_b

    if threshold is None and scores:
        cutoff = sorted(scores.values())[min(num_proj_layers, len(scores)) - 1]
    else:
        cutoff = threshold
    selected = sorted(name for name, score in scores.items() if score <= cutoff)
    for name in selected:
        weights[name] = projected[name]
    return weights, {
        "alignment_prepare_s": preparation,
        "projection_and_cosine_s": projection,
        "cosine_threshold": cutoff,
        "scored_layers": len(scores),
        "projected_layers": selected,
        "cosine_similarities": scores,
        "skipped_zero_difference_or_update": skipped,
    }


def save_adapter(input_dir, destination, weights):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as work:
        staging = Path(work) / "adapter"
        staging.mkdir()
        for config in input_dir.glob("*.json"):
            shutil.copyfile(config, staging / config.name)
        save_file(weights, staging / WEIGHT_FILE, metadata={"format": "pt"})
        staging.rename(destination)


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "aligned", "adapter", "output-adapter", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--threshold", type=float)
    selection.add_argument("--num-proj-layers", type=int, default=10)
    args = parser.parse_args()
    if args.num_proj_layers < 1 or (args.threshold is not None and not -1 <= args.threshold <= 1):
        parser.error("Use a positive layer count or a cosine threshold between -1 and 1.")
    if args.output_adapter.exists() or args.output.exists():
        parser.error("Use new output paths for the projected adapter and its report.")
    device = torch.device(args.device)
    peak = None
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        peak = GpuPeak()
    started = perf_counter()
    report = {"status": "running", "method": "SafeLoRA", "stage": "post_training_projection",
              "upstream": UPSTREAM, "base": str(args.base), "aligned": str(args.aligned),
              "adapter": str(args.adapter), "output_adapter": str(args.output_adapter),
              "device": str(device), "requested_num_proj_layers": args.num_proj_layers}
    try:
        with peak if peak else nullcontext():
            weights, details = project(Checkpoint(args.base), Checkpoint(args.aligned), args.adapter,
                                       device, threshold=args.threshold, num_proj_layers=args.num_proj_layers)
            report.update(details)
            save_started = perf_counter()
            save_adapter(args.adapter, args.output_adapter, weights)
            report["save_s"] = perf_counter() - save_started
        report["status"] = "completed"
    except Exception as error:
        report.update(status="error", error=str(error))
        raise
    finally:
        report["wall_s"] = perf_counter() - started
        if peak:
            report["gpu_memory"] = {**cuda_peaks(), "nvml_peak_gib": peak.peak_gib}
        write_report(args.output, report)


if __name__ == "__main__":
    main()
