import json
import re

import torch

from ..identification import compute_nc_msi, matrix_parameters
from ..interventions import safety_enhancement_tuning, safety_preserving_adaptation
from ..runtime.artifacts import file_sha256, load_bank, save_model
from ..runtime.data import read_rows
from .model_setup import judged_objective, load_target, target_identity


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    bank = load_bank(args.bank)
    selection = bank["top_coordinates" if args.command == "set" else "bottom_coordinates"]
    if not selection:
        raise ValueError(f"The bank has no selection for {args.command.upper()}.")
    rows = read_rows(args.data, args.modality, training=True, limit=args.steps * args.grad_accum)
    refresh_rows = None
    settings = bank["attribution"]
    if args.command == "spa":
        if args.attribution_data is None or file_sha256(args.attribution_data) != bank["attribution_data_sha256"]:
            raise ValueError("SPA requires the same attribution JSONL used for identification.")
        refresh_rows = read_rows(
            args.attribution_data, args.modality, limit=settings["n"],
            sample_seed=settings["seed"] if bank["schema"] == 2 else None,
        )
        args.judge = args.judge or bank["judge"]

    target = load_target(args, bank["target"])
    model = target.model
    if target_identity(args, target) != bank["target"]:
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
        objective = judged_objective(target, args, settings)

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
                  "bank_sha256": file_sha256(args.bank), "data_sha256": file_sha256(args.data),
                  "seed": args.seed, "grad_accum": args.grad_accum}
    save_model(args.output, target, metrics, provenance)
    print(json.dumps({"checkpoint": str(args.output)}))
