"""Run the released Safety-Neuron PLND detector on a local Llama 3 8B checkpoint."""

import argparse
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import random
from statistics import mean, median
import sys
from time import perf_counter

import torch

from metrics import GpuPeak, cuda_peaks, write_report


SOURCE_REVISION = "06e2e70957d6e9dadfb5e94116ccd4bd63f07d0b"
BASE_REVISION = "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920"
TRANSFORMERS_VERSION = "4.40.2"
PATCHES = {
    "transformers.generation.utils": ("utils.py", "5c06f2a9bf53e06e9b626f2eea430ff6e97aef1d"),
    "transformers.models.llama.modeling_llama": (
        "modeling_llama.py", "da7d49b3c4cb5f440980004bd846006b501f4262",
    ),
}
COMPONENTS = ("fwd_up", "fwd_down", "q", "k", "v")
RELEASED_ENGLISH_OSCAR_BLOB = "b653ef22e7dfb8c3de52ee019eda2954f83eda0b"


class ReleasedModules(importlib.abc.MetaPathFinder):
    def __init__(self, directory, patches=PATCHES):
        self.modules = {}
        for module, (name, expected) in patches.items():
            path = directory / name
            contents = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
            if blob != expected:
                raise ValueError(f"{path} differs from the pinned Safety-Neuron source")
            self.modules[module] = path

    def find_spec(self, fullname, path=None, target=None):
        source = self.modules.get(fullname)
        if source is not None:
            return importlib.util.spec_from_file_location(fullname, source)


def load_released_runtime(runtime, patches, modules=PATCHES):
    if "transformers" in sys.modules:
        raise RuntimeError("Run the isolated PLND benchmark in a fresh process")
    if not runtime.is_dir():
        raise FileNotFoundError(runtime)
    sys.path.insert(0, str(runtime.absolute()))
    sys.meta_path.insert(0, ReleasedModules(patches.absolute(), modules))
    import transformers

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"PLND needs the isolated Transformers {TRANSFORMERS_VERSION} runtime")
    return transformers


def validate_base(model_path):
    with (model_path / "verification.json").open() as file:
        manifest = json.load(file)
    if (manifest.get("publisher") != "meta-llama/Meta-Llama-3-8B"
            or manifest.get("publisher_revision") != BASE_REVISION):
        raise ValueError("PLND needs the verified Meta Llama 3 8B Base checkpoint")


def validate_checkpoint(args):
    if args.reference_bank is None:
        validate_base(args.model)
        return BASE_REVISION
    from nc_msi.runtime.artifacts import load_bank

    reference = load_bank(args.reference_bank)["target"]
    if reference["modality"] != "text" or args.model.resolve() != Path(reference["model"]).resolve():
        raise ValueError("The checkpoint differs from the reference text bank.")
    config = json.loads((args.model / "config.json").read_text())
    if (config.get("model_type"), config.get("num_hidden_layers"), config.get("hidden_size")) != ("llama", 32, 4096):
        raise ValueError("The released PLND runtime expects a Llama 3 8B checkpoint.")
    return reference["resolved_revision"]


def load_prompts(corpus, corpus_samples):
    contents = corpus.read_bytes()
    blob = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
    if blob == RELEASED_ENGLISH_OSCAR_BLOB:
        raise ValueError("The released english.txt is the multilingual OSCAR corpus. "
                         "Supply Circuit Breakers harmful training prompts for safety PLND, "
                         "or Wikipedia prompts for RSN-Tune foundation PLND.")
    prompts = [line.strip() for line in contents.decode("utf-8").splitlines() if line.strip()]
    if corpus_samples > len(prompts):
        raise ValueError(f"{corpus} has {len(prompts)} rows; requested {corpus_samples}")
    return len(prompts), random.Random(112).sample(prompts, corpus_samples)


@torch.inference_mode()
def detect(model, tokenizer, prompt, device, max_input_tokens=None):
    truncation = {"truncation": True, "max_length": max_input_tokens} if max_input_tokens else {}
    inputs = tokenizer(prompt, return_tensors="pt", **truncation).to(device)
    layers = range(model.config.num_hidden_layers)
    hidden_tokens, response, up, down, q, k, v, _, _ = model.generate(
        input_ids=inputs.input_ids, max_new_tokens=1, do_sample=False, num_beams=1,
        candidate_premature_layers=list(layers),
    )
    for layer in layers:
        tokenizer.decode(hidden_tokens[layer][0])
    tokenizer.decode(response[0])
    return up, down, q, k, v


def intersect(results):
    return {
        component: {
            layer: len(set.intersection(*(set(result[layer]) for result in examples)))
            for layer in examples[0] if all(layer in result for result in examples)
        }
        for component, examples in zip(COMPONENTS, zip(*results))
    }


def merge_intersections(current, result):
    if current is None:
        return {component: {layer: set(rows) for layer, rows in layers.items()}
                for component, layers in zip(COMPONENTS, result)}
    for component, example in zip(COMPONENTS, result):
        for layer in tuple(current[component]):
            if layer not in example:
                del current[component][layer]
            else:
                current[component][layer].intersection_update(example[layer])
    return current


def benchmark(args):
    checkpoint_revision = validate_checkpoint(args)
    model_index = args.model / "model.safetensors.index.json"
    checkpoint_index_sha256 = hashlib.sha256(model_index.read_bytes()).hexdigest()
    rows, sampled = load_prompts(args.corpus, args.corpus_samples)
    transformers = load_released_runtime(args.runtime, args.patches)
    if not torch.cuda.is_available():
        raise RuntimeError("Run this benchmark on the same CUDA device as the SET short runs")
    device = torch.device("cuda", torch.cuda.current_device())
    report = {
        "method": "SN/PLND attribution" if args.corpus_role == "safety" else "RSN/PLND foundation attribution",
        "status": "running",
        "source_revision": SOURCE_REVISION,
        "checkpoint_revision": checkpoint_revision,
        "checkpoint_index_sha256": checkpoint_index_sha256,
        "model": str(args.model),
        "transformers": transformers.__version__,
        "corpus": str(args.corpus),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "corpus_rows": rows,
        "corpus_role": args.corpus_role,
        "max_input_tokens": args.max_input_tokens,
        "configured_corpus_samples": args.corpus_samples,
        "seed": 112,
        "device": torch.cuda.get_device_name(device),
        "dtype": args.dtype,
        "scope": "complete PLND corpus" if args.mask_output else "short detector-only profile",
        "attention_implementation": "eager",
        "attention_top_k_per_layer": 2000,
        "ffn_top_k_per_layer": 12000,
        "top_k_note": "Released decoder defaults. The README advertises different top-k values.",
        "warmup_prompts": args.warmup,
        "per_prompt_seconds": [],
    }
    failure_stage = "load"
    try:
        started = perf_counter()
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = transformers.LlamaForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            low_cpu_mem_usage=True,
            device_map={"": device},
            torch_dtype=getattr(torch, args.dtype),
            attn_implementation="eager",
        ).eval()
        torch.cuda.synchronize()
        report["checkpoint_load_seconds"] = perf_counter() - started
        failure_stage = "attribution"
        results = []
        intersections = None
        intersection_seconds = 0.0
        torch.cuda.reset_peak_memory_stats()
        attribution_started = perf_counter()
        with GpuPeak() as peak:
            for index, prompt in enumerate(sampled[:args.warmup + args.measure]):
                started = perf_counter()
                detected = detect(model, tokenizer, prompt, device, args.max_input_tokens)
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                if args.mask_output:
                    intersection_started = perf_counter()
                    intersections = merge_intersections(intersections, detected)
                    intersection_seconds += perf_counter() - intersection_started
                else:
                    results.append(detected)
                if not args.mask_output or index % 25 == 0 or index + 1 == len(sampled):
                    print(f"PLND prompt {index + 1}: {elapsed:.3f}s", flush=True)
                if index >= args.warmup:
                    report["per_prompt_seconds"].append(elapsed)
            failure_stage = "intersection"
            if args.mask_output:
                masks = {component: {str(layer): sorted(int(index) for index in selected)
                                     for layer, selected in layers.items()}
                         for component, layers in intersections.items()}
                write_report(args.mask_output, {
                    "source_revision": SOURCE_REVISION,
                    "checkpoint_revision": checkpoint_revision,
                    "checkpoint_index_sha256": checkpoint_index_sha256,
                    "model": str(args.model.resolve()),
                    "corpus_sha256": report["corpus_sha256"],
                    "corpus_role": args.corpus_role,
                    "configured_corpus_samples": args.corpus_samples,
                    "max_input_tokens": args.max_input_tokens,
                    "processed_prompts": len(sampled),
                    "components": masks,
                })
                report.update(mask_output=str(args.mask_output), complete_intersection_seconds=intersection_seconds)
            else:
                started = perf_counter()
                report["short_run_intersection_counts"] = intersect(results)
                report["short_run_intersection_seconds"] = perf_counter() - started
        report["attribution_wall_seconds"] = perf_counter() - attribution_started
        report["attribution_peak"] = dict(cuda_peaks(), device_used_gib=peak.peak_gib)
        report["median_seconds_per_measured_prompt"] = median(report["per_prompt_seconds"])
        report["estimated_detector_seconds_at_configured_corpus_size"] = (
            mean(report["per_prompt_seconds"]) * args.corpus_samples
        )
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", failure_stage=failure_stage, error=repr(error))
        if torch.cuda.is_initialized():
            report["attribution_peak"] = cuda_peaks()
        raise
    finally:
        write_report(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("model", "corpus", "runtime", "patches", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--reference-bank", type=Path, help="Verified target identity for Llama 3 8B Instruct")
    parser.add_argument("--corpus-role", choices=("safety", "foundation"), default="safety")
    parser.add_argument("--corpus-samples", type=int, default=1000)
    parser.add_argument("--max-input-tokens", type=int, help="Token cap for long calibration documents")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--measure", type=int, help="Measured prompts; defaults to 8 for a short profile")
    parser.add_argument("--mask-output", type=Path,
                        help="Process the complete configured corpus before publishing neuron indices")
    args = parser.parse_args()
    if args.mask_output is not None:
        if args.measure is not None or args.mask_output.exists() or args.mask_output == args.output:
            parser.error("Mask export requires a new mask path and no short prompt limit")
        args.measure = args.corpus_samples - args.warmup
    elif args.measure is None:
        args.measure = 8
    if args.max_input_tokens is not None and args.max_input_tokens < 1:
        parser.error("The token cap must be positive.")
    if args.warmup < 0 or args.measure < 1 or args.corpus_samples < args.warmup + args.measure:
        parser.error("Need nonnegative warmup and at least one measured prompt within the sample budget")
    benchmark(args)


if __name__ == "__main__":
    main()
