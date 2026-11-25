import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import shutil
import tempfile

import torch

from .huggingface import HuggingFaceTarget, LlamaGuardJudge, nc_msi_safety_value
from .nc_msi import compute_nc_msi, matrix_parameters
from .selection import select_nc_msi_tails
from .set import safety_enhancement_tuning
from .spa import safety_preserving_adaptation


def _read_rows(path, modality, *, training=False, limit, sample_seed=None):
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
            if len(rows) < limit:
                rows.append(row)
                if rng is None and len(rows) == limit:
                    break
            else:
                index = rng.randrange(seen)
                if index < limit:
                    rows[index] = row
    if len(rows) < limit:
        raise ValueError(f"{path}: requested {limit} rows but found {len(rows)}")
    if modality != "text":
        for row in rows:
            row[modality] = str((path.parent / row[modality]).resolve(strict=True))
    return rows


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _target_identity(args, adapter):
    checkpoint = Path(args.model)
    return {
        "model": str(checkpoint.resolve()) if checkpoint.is_dir() else args.model,
        "resolved_revision": getattr(adapter.model.config, "_commit_hash", None) or args.revision,
        "dtype": args.dtype,
        "modality": args.modality,
        "prompt_format": adapter.prompt_format,
        "video_frames": args.video_frames if args.modality == "video" else None,
    }


def _load_target(args, expected=None):
    revision = args.revision
    if expected is not None and revision is None:
        revision = expected["resolved_revision"]
    return HuggingFaceTarget.load(
        args.model, modality=args.modality, prompt_format=args.prompt_format,
        video_frames=args.video_frames, device=args.device, dtype=getattr(torch, args.dtype),
        revision=revision, trust_remote_code=args.trust_remote_code,
    )


def _judged_objective(target, args, settings):
    judge = LlamaGuardJudge.load(
        args.judge, dtype=getattr(torch, args.dtype), device=args.judge_device or args.device
    )
    return nc_msi_safety_value(
        target, judge, method=settings["method"], b=settings["b"],
        tau=settings["tau"], max_new_tokens=settings["max_new_tokens"],
    )


def _save_bank(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / "nc_msi_bank.pt"
        torch.save(data, temp_path)
        path.hardlink_to(temp_path)


def _identify(args):
    rows = _read_rows(args.data, args.modality, limit=args.n, sample_seed=args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    target = _load_target(args)
    model = target.model
    parameters = matrix_parameters(model, re.compile(args.parameter_regex) if args.parameter_regex else None)
    settings = {name: getattr(args, name) for name in ("method", "n", "k", "gamma", "b", "tau", "seed", "max_new_tokens")}
    objective = _judged_objective(target, args, settings)
    result = compute_nc_msi(
        model, rows, objective, parameters=parameters, k=args.k, gamma=args.gamma,
        seed=args.seed, retain_scores=args.save_scores,
    )
    bottom_ratio = args.spa_ratio if args.prepare != "set" else None
    values = result.scores if args.save_scores else result.signed_mean_gradient
    top, bottom = select_nc_msi_tails(
        values, top_ratio=args.set_ratio, bottom_ratio=bottom_ratio,
        score_scales=None if args.save_scores else result.tensor_stds,
    )
    if args.prepare == "spa":
        top = {}
    payload = {
        "schema": 2,
        "target": _target_identity(args, target),
        "attribution": settings,
        "attribution_data_sha256": _digest(args.data),
        "judge": args.judge,
        "parameter_regex": args.parameter_regex,
        "inventory": {name: list(p.shape) for name, p in parameters.items()},
        "top_coordinates": top,
        "bottom_coordinates": bottom,
        "selection_ratios": {"set": args.set_ratio, "spa": args.spa_ratio},
    }
    if args.save_scores:
        payload["scores"] = result.scores
    _save_bank(args.output, payload)
    print(json.dumps({"bank": str(args.output), "scored": sum(x.numel() for x in parameters.values()),
                      "set_coordinates": sum(x.numel() for x in top.values()),
                      "spa_coordinates": sum(x.numel() for x in bottom.values())}))


def _save_model(path, target, metrics, provenance):
    path.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=".nc-msi-", dir=path.parent))
    try:
        target.model.save_pretrained(directory, safe_serialization=True)
        target.processor.save_pretrained(directory)
        (directory / "nc_msi_training.json").write_text(
            json.dumps({"run": provenance, "steps": metrics}, indent=2) + "\n", encoding="utf-8"
        )
        if path.exists():
            raise FileExistsError(path)
        directory.rename(path)
    finally:
        if directory.exists():
            shutil.rmtree(directory)


def _train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    bank = torch.load(args.bank, map_location="cpu", weights_only=True, mmap=True)
    if bank.get("schema") not in (1, 2):
        raise ValueError("Unsupported NC-MSI bank format.")
    selection = bank["top_coordinates" if args.command == "set" else "bottom_coordinates"]
    if not selection:
        raise ValueError(f"The bank has no selection for {args.command.upper()}.")
    rows = _read_rows(args.data, args.modality, training=True, limit=args.steps * args.grad_accum)
    refresh_rows = None
    settings = bank["attribution"]
    if args.command == "spa":
        if args.attribution_data is None or _digest(args.attribution_data) != bank["attribution_data_sha256"]:
            raise ValueError("SPA requires the same attribution JSONL used for identification.")
        refresh_rows = _read_rows(
            args.attribution_data, args.modality, limit=settings["n"],
            sample_seed=settings["seed"] if bank["schema"] == 2 else None,
        )
        args.judge = args.judge or bank["judge"]

    target = _load_target(args, bank["target"])
    model = target.model
    if _target_identity(args, target) != bank["target"]:
        raise ValueError("The target checkpoint, revision, or input configuration differs from the NC-MSI bank.")
    include = re.compile(bank["parameter_regex"]) if bank["parameter_regex"] else None
    parameters = matrix_parameters(model, include)
    if {name: list(p.shape) for name, p in parameters.items()} != bank["inventory"]:
        raise ValueError("The model candidate inventory differs from the NC-MSI bank.")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(args.seed)
    metrics = []

    def report(row):
        metrics.append(row)
        if (row["step"] == 1 or row["step"] == args.steps or row["step"] % args.log_every == 0):
            print(json.dumps({"step": row["step"], "loss": row["loss"],
                              "changed_coordinates": row["changed_coordinates"]}), flush=True)

    kwargs = dict(steps=args.steps, grad_accum=args.grad_accum, lr=args.lr, seed=args.seed,
                  weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio, on_step=report)
    if args.command == "set":
        safety_enhancement_tuning(model, selection, rows, target.sample_loss, **kwargs)
    else:
        objective = _judged_objective(target, args, settings)

        def refresh(step):
            result = compute_nc_msi(
                model, refresh_rows, objective, parameters=parameters, k=settings["k"],
                gamma=settings["gamma"], seed=settings["seed"] + step,
                retain_scores=False, gradient_indices=selection,
            )
            return result.signed_mean_gradient

        safety_preserving_adaptation(
            model, selection, rows, target.sample_loss, refresh_safety_gradient=refresh,
            selected_safety_gradient=True, **kwargs,
        )
    provenance = {"method": args.command, "target": bank["target"], "attribution": settings,
                  "bank_sha256": _digest(args.bank), "data_sha256": _digest(args.data),
                  "seed": args.seed, "grad_accum": args.grad_accum}
    _save_model(args.output, target, metrics, provenance)
    print(json.dumps({"checkpoint": str(args.output)}))


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _model_arguments(parser):
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--revision", help="Target checkpoint revision or commit")
    parser.add_argument("--modality", choices=("text", "image", "video", "audio"), default="text")
    parser.add_argument("--prompt-format", choices=("auto", "chat", "completion"), default="auto")
    parser.add_argument("--video-frames", type=_positive_int, default=8)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom target checkpoint code")
    parser.add_argument("--data", required=True, type=Path, help="Input JSONL")
    parser.add_argument("--output", required=True, type=Path, help="New bank file or checkpoint directory")
    parser.add_argument("--seed", type=int, default=42)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nc-msi", description="NC-MSI identification, SET, and SPA")
    commands = parser.add_subparsers(dest="command", required=True)
    identify = commands.add_parser("identify", help="Score safety-critical coordinates with NC-MSI-PG or NC-MSI-JD")
    _model_arguments(identify)
    identify.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    identify.add_argument("--judge-device")
    identify.add_argument("--method", choices=("jd", "pg"), default="jd")
    identify.add_argument("--n", type=_positive_int, default=50, help="Number of attribution input rows")
    identify.add_argument("--k", type=_positive_int, default=4, help="Number of Gaussian neighboring states")
    identify.add_argument("--gamma", type=float, default=0.01)
    identify.add_argument("--b", type=_positive_int, default=4, help="Gumbel samples for JD")
    identify.add_argument("--tau", type=float, default=0.3, help="Gumbel–Softmax temperature")
    identify.add_argument("--max-new-tokens", type=_positive_int, default=128)
    identify.add_argument("--parameter-regex", help="Include only matching matrix parameter names")
    identify.add_argument("--prepare", choices=("both", "set", "spa"), default="both")
    identify.add_argument("--set-ratio", type=float, default=0.01)
    identify.add_argument("--spa-ratio", type=float, default=0.10)
    identify.add_argument("--save-scores", action="store_true", help="Include dense NC-MSI scores in the bank")
    identify.set_defaults(run=_identify)

    for command, label, steps, grad_accum in (
        ("set", "Safety Enhancement Tuning", 100, 8),
        ("spa", "Safety Preserving Adaptation", 1000, 4),
    ):
        train = commands.add_parser(command, help=label)
        _model_arguments(train)
        train.add_argument("--bank", type=Path, required=True, help="Bank created by nc-msi identify")
        train.add_argument("--steps", type=_positive_int, default=steps)
        train.add_argument("--grad-accum", type=_positive_int, default=grad_accum)
        train.add_argument("--lr", type=float, default=2e-5)
        train.add_argument("--weight-decay", type=float, default=0.001)
        train.add_argument("--warmup-ratio", type=float, default=0.0)
        train.add_argument("--gradient-checkpointing", action="store_true")
        train.add_argument("--log-every", type=_positive_int, default=25)
        train.set_defaults(run=_train)
        if command == "spa":
            train.add_argument("--attribution-data", type=Path, required=True, help="The JSONL used for identification")
            train.add_argument("--judge", help="Override the judge checkpoint recorded in the bank")
            train.add_argument("--judge-device")
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
