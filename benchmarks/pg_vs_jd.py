"""Compare NC-MSI-PG and NC-MSI-JD scoring on one GPU and one text sample pool."""

from argparse import ArgumentParser
from pathlib import Path
import re
from time import perf_counter

import torch

from efficiency import LLAMA_PROJECTIONS
from metrics import GpuPeak, cuda_peaks, write_report
from nc_msi.identification import compute_nc_msi, matrix_parameters
from nc_msi.models import HuggingFaceTarget, LlamaGuardJudge, nc_msi_safety_value
from nc_msi.runtime.artifacts import file_sha256
from nc_msi.runtime.data import read_rows


def measure(target, judge, parameters, rows, method, args):
    objective = nc_msi_safety_value(target, judge, method=method, b=args.b,
                                    tau=args.tau, max_new_tokens=args.max_new_tokens)
    kwargs = dict(parameters=parameters, gamma=args.gamma, retain_scores=False,
                  accumulate_on_device=True, return_device_gradients=True)
    torch.cuda.empty_cache()
    warmed = compute_nc_msi(target.model, rows[:1], objective, k=1, seed=args.seed + 398, **kwargs)
    del warmed
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    backward_terms = 0

    def instrument(row, *, seed):
        nonlocal backward_terms
        value = objective(row, seed=seed)
        backward_terms += int(value.requires_grad)
        return value

    with GpuPeak() as peak:
        started = perf_counter()
        estimate = compute_nc_msi(target.model, rows, instrument, k=args.k, seed=args.seed, **kwargs)
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        peaks = cuda_peaks()
    del estimate
    return {"scoring_seconds": elapsed, "objectives": args.k * len(rows),
            "seconds_per_objective": elapsed / (args.k * len(rows)),
            "objectives_with_gradient": backward_terms,
            "gpu_memory": {**peaks, "nvml_peak_gib": peak.peak_gib}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--data", type=Path, required=True, help="Text attribution JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--parameter-regex", default=LLAMA_PROJECTIONS)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--b", type=int, default=4, help="Gumbel samples used by JD.")
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--tau", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.k, args.n, args.b, args.max_new_tokens) < 1:
        parser.error("The sample counts and token limit must be positive.")
    if args.output.exists():
        parser.error("Use a new report path.")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This benchmark requires an NVIDIA CUDA device and NVML.")

    with torch.cuda.device(device):
        started = perf_counter()
        target = HuggingFaceTarget.load(args.model, modality="text", prompt_format="auto", video_frames=8,
                                       device=args.device, dtype=torch.bfloat16)
        judge = LlamaGuardJudge.load(args.judge, device=args.device, dtype=torch.bfloat16)
        parameters = matrix_parameters(target.model, re.compile(args.parameter_regex))
        if not parameters:
            raise ValueError("The parameter regex matched no candidate matrices.")
        selected = {id(parameter) for parameter in parameters.values()}
        for parameter in target.model.parameters():
            parameter.requires_grad_(id(parameter) in selected)
        rows = read_rows(args.data, "text", limit=args.n, sample_seed=args.seed)
        torch.cuda.synchronize()
        report = {"status": "running", "comparison": "short scoring-only paired probe",
                  "model": args.model, "judge": args.judge, "data": str(args.data),
                  "data_sha256": file_sha256(args.data), "gpu": torch.cuda.get_device_name(device),
                  "dtype": "bfloat16", "seed": args.seed, "K": args.k, "N": args.n, "JD_B": args.b,
                  "gamma": args.gamma, "tau": args.tau, "max_new_tokens": args.max_new_tokens,
                  "parameter_regex": args.parameter_regex,
                  "candidate_parameters": sum(parameter.numel() for parameter in parameters.values()),
                  "shared_model_load_seconds": perf_counter() - started, "methods": {}}
        for method in ("pg", "jd"):
            result = measure(target, judge, parameters, rows, method, args)
            report["methods"][method] = result
            print(f"{method.upper()} {result['seconds_per_objective']:.4f} s/objective", flush=True)
            write_report(args.output, report)
        report["status"] = "completed"
        report["jd_to_pg_time_ratio"] = (report["methods"]["jd"]["scoring_seconds"]
                                         / report["methods"]["pg"]["scoring_seconds"])
        write_report(args.output, report)


if __name__ == "__main__":
    main()
