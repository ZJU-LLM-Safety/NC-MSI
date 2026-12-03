import argparse
import os
from pathlib import Path

import torch

from .runtime.configuration import parse_experiment_arguments
from .workflows.identify import identify
from .workflows.train import train


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _model_arguments(parser):
    parser.add_argument("--config", type=Path, help="TOML experiment preset")
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--revision", help="Target checkpoint revision or commit")
    parser.add_argument("--modality", choices=("text", "image", "video", "audio"), default="text")
    parser.add_argument("--prompt-format", choices=("auto", "chat", "completion"), default="auto")
    parser.add_argument("--video-frames", type=_positive_int, default=8)
    parser.add_argument("--device", default="auto", help="auto, balanced, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom target checkpoint code")
    parser.add_argument("--data", required=True, type=Path, help="Input JSONL")
    parser.add_argument("--output", required=True, type=Path, help="New bank file or checkpoint directory")
    parser.add_argument("--seed", type=int, default=42)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nc-msi", description="NC-MSI identification, SET, and SPA")
    commands = parser.add_subparsers(dest="command", required=True)
    identify_parser = commands.add_parser("identify", help="Score safety-critical coordinates with NC-MSI-PG or NC-MSI-JD")
    _model_arguments(identify_parser)
    identify_parser.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    identify_parser.add_argument("--judge-device")
    identify_parser.add_argument("--method", choices=("jd", "pg"), default="jd")
    identify_parser.add_argument("--n", type=_positive_int, default=50, help="Number of attribution input rows")
    identify_parser.add_argument("--k", type=_positive_int, default=4, help="Number of Gaussian neighboring states")
    identify_parser.add_argument("--gamma", type=float, default=0.01)
    identify_parser.add_argument("--b", type=_positive_int, default=4, help="Gumbel samples for JD")
    identify_parser.add_argument("--tau", type=float, default=0.3, help="Gumbel-Softmax temperature")
    identify_parser.add_argument("--max-new-tokens", type=_positive_int, default=128)
    identify_parser.add_argument("--parameter-regex", help="Include only matching matrix parameter names")
    identify_parser.add_argument("--prepare", choices=("both", "set", "spa"), default="both")
    identify_parser.add_argument("--set-ratio", type=float, default=0.01)
    identify_parser.add_argument("--spa-ratio", type=float, default=0.10)
    identify_parser.add_argument("--profile-cost", action="store_true",
                                 help="Report elapsed time and PyTorch CUDA peaks by attribution phase.")
    identify_parser.add_argument("--profile-only", action="store_true",
                                 help="Profile scoring and ranking without writing another bank.")
    identify_parser.add_argument("--save-scores", action="store_true", help="Include dense NC-MSI scores in the bank")
    identify_parser.add_argument("--save-signed-gradient", action="store_true",
                                 help="Include the dense signed attribution gradient in the bank.")
    identify_parser.add_argument("--attribution-accumulation", choices=("cpu", "auto", "device"), default="cpu",
                                 help="Choose where to accumulate gradients. Auto retries on CPU after device OOM.")
    identify_parser.add_argument("--offload-judge", action="store_true",
                                 help="Offload judge to pinned CPU RAM and swap with target during JD scoring.")
    identify_parser.set_defaults(run=identify)

    for command, label, steps, grad_accum in (
        ("set", "Safety Enhancement Tuning", 100, 8),
        ("spa", "Safety Preserving Adaptation", 1000, 4),
    ):
        train_parser = commands.add_parser(command, help=label)
        _model_arguments(train_parser)
        train_parser.add_argument("--bank", type=Path, required=True, help="Bank created by nc-msi identify")
        train_parser.add_argument("--steps", type=_positive_int, default=steps)
        train_parser.add_argument("--grad-accum", type=_positive_int, default=grad_accum)
        train_parser.add_argument("--lr", type=float, default=2e-5)
        train_parser.add_argument("--weight-decay", type=float, default=0.001)
        train_parser.add_argument("--warmup-ratio", type=float, default=0.0)
        train_parser.add_argument("--gradient-checkpointing", action="store_true")
        train_parser.add_argument("--log-every", type=_positive_int, default=25)
        train_parser.set_defaults(run=train)
        if command == "spa":
            train_parser.add_argument("--safety-objective", choices=("jd", "small-ce"), default="jd",
                                      help="Choose JD or freshly differentiated small-batch safety CE")
            train_parser.add_argument("--attribution-data", type=Path,
                                      help="Identification JSONL for JD (optional if bank includes signed_mean_gradient)")
            train_parser.add_argument("--online-jd-budget", nargs=3, type=_positive_int, metavar=("K", "N", "B"),
                                      help="Online JD budget per refresh (K, N, B >= 1; within offline bank budgets)")
            train_parser.add_argument("--jd-max-new-tokens", type=_positive_int,
                                      help="Override JD rollout length during SPA refreshes")
            train_parser.add_argument("--safety-data", type=Path,
                                      help="Supervised safety JSONL required for small-ce")
            train_parser.add_argument("--safety-batch-size", type=_positive_int, default=4,
                                      help="Number of samples per small-ce safety update (pool of 100)")
            train_parser.add_argument("--judge", help="Override the judge checkpoint recorded in the bank")
            train_parser.add_argument("--judge-device")
            train_parser.add_argument("--offload-judge", action="store_true",
                                      help="Offload judge to pinned CPU RAM during JD refreshes")
            train_parser.add_argument("--safety-refresh-interval", type=int, default=0,
                                      help="Refresh every M optimizer steps; 0 uses the initial safety gradient only")
            train_parser.add_argument("--safety-ema-decay", type=float, default=0.0,
                                      help="EMA decay alpha in [0, 1) to smooth safety gradients across refreshes")
            train_parser.add_argument("--adaptive-refresh-max-age", type=int, default=0,
                                      help="If >= 1, enable conflict-triggered adaptive refresh with max staleness M_max")
            train_parser.add_argument("--state-dtype", choices=("fp32", "bf16"), default="bf16",
                                      help="SafeAdamW optimizer state precision: bf16 (Triton-fused, low VRAM) or fp32")
            train_parser.add_argument("--bounded-rounding-repair", action="store_true",
                                      help="Accept a small, FP64-certified positive rounding residual early (fp32 state)")
            train_parser.add_argument("--safety-grad-accumulation", choices=("auto", "device", "cpu"), default="auto",
                                      help="Accumulate JD safety gradients on device, with CPU fallback in auto mode")
    args = parse_experiment_arguments(parser, argv)
    if "OMP_NUM_THREADS" not in os.environ and hasattr(os, "sched_getaffinity"):
        torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    args.run(args)


if __name__ == "__main__":
    main()
