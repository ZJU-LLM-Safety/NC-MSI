from contextlib import ExitStack
import json
import re
from time import perf_counter

import torch

from ..identification import compute_nc_msi, matrix_parameters, select_nc_msi_tails
from ..runtime.artifacts import file_sha256, save_bank
from ..runtime.data import read_rows
from .model_setup import judged_objective, load_target, target_identity


def identify(args):
    rows = read_rows(args.data, args.modality, limit=args.n, sample_seed=args.seed)
    profile = getattr(args, "profile_cost", False)
    profile_only = getattr(args, "profile_only", False)
    if profile_only and not profile:
        raise ValueError("Profile-only identification requires --profile-cost.")
    if not profile_only and args.output.exists():
        raise FileExistsError(args.output)
    devices = []
    phase_costs = {}

    def report_cost(label, started):
        if profile:
            for device in devices:
                torch.cuda.synchronize(device)
            phase_costs[label] = {
                "seconds": perf_counter() - started,
                "cuda": {
                    str(device): {
                        "allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                        "reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
                    }
                    for device in devices
                },
            }
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
        return perf_counter()

    started = perf_counter()
    target = load_target(args)
    model = target.model
    include = re.compile(args.parameter_regex) if args.parameter_regex else None
    parameters = matrix_parameters(model, include)
    excluded = []
    if include is not None:
        candidate_ids = {id(parameter) for parameter in parameters.values()}
        excluded = [parameter for parameter in model.parameters()
                    if parameter.requires_grad and id(parameter) not in candidate_ids]
    gradient_scope = {
        "restrict_to_candidates": include is not None,
        "excluded_trainable_tensors": len(excluded),
        "excluded_trainable_coordinates": sum(parameter.numel() for parameter in excluded),
    }
    settings = {name: getattr(args, name) for name in ("method", "n", "k", "gamma", "b", "tau", "seed", "max_new_tokens")}
    objective = judged_objective(target, args, settings)
    if profile and torch.cuda.is_available():
        devices = [device for device in range(torch.cuda.device_count()) if torch.cuda.memory_allocated(device)]
    started = report_cost("load", started)

    def estimate(accumulate_on_device):
        start = perf_counter()
        storage = "device" if accumulate_on_device else "cpu"

        def report(completed, total):
            if completed == 1 or completed % 10 == 0 or completed == total:
                print(json.dumps({"phase": "attribution", "completed": completed,
                                  "total": total, "seconds": perf_counter() - start,
                                  "accumulation": storage}), flush=True)

        print(json.dumps({"phase": "attribution", "accumulation": storage,
                          "gradient_scope": gradient_scope}), flush=True)
        pristine_backup = None
        if not accumulate_on_device and any(p.is_cuda for p in parameters.values()):
            pristine_backup = {
                name: param.detach().reshape(-1).to("cpu", non_blocking=False).pin_memory()
                for name, param in parameters.items()
                if param.is_cuda
            }
        with ExitStack() as restore_gradients:
            for parameter in excluded:
                parameter.requires_grad_(False)
                restore_gradients.callback(parameter.requires_grad_, True)
            return compute_nc_msi(
                model, rows, objective, parameters=parameters, k=args.k, gamma=args.gamma,
                seed=args.seed, retain_scores=args.save_scores,
                accumulate_on_device=accumulate_on_device, on_objective=report,
                pristine_backup=pristine_backup,
            )

    accumulation = getattr(args, "attribution_accumulation", "cpu")
    accumulate_on_device = accumulation != "cpu"
    try:
        result = estimate(accumulate_on_device)
    except torch.OutOfMemoryError:
        if accumulation != "auto":
            raise
        result = None
    if result is None:
        print(json.dumps({"phase": "attribution", "retry": "cpu", "reason": "device_oom"}), flush=True)
        accumulate_on_device = False
        result = estimate(False)

    started = report_cost("score_compute_including_finalization", started)
    print(json.dumps({"phase": "coordinate_selection"}), flush=True)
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
        "target": target_identity(args, target),
        "attribution": settings,
        "attribution_accumulation": "device" if accumulate_on_device else "cpu",
        "gradient_scope": gradient_scope,
        "attribution_data_sha256": file_sha256(args.data),
        "judge": args.judge,
        "parameter_regex": args.parameter_regex,
        "inventory": {name: list(p.shape) for name, p in parameters.items()},
        "top_coordinates": top,
        "bottom_coordinates": bottom,
        "selection_ratios": {"set": args.set_ratio, "spa": args.spa_ratio},
    }
    if args.save_scores:
        payload["scores"] = result.scores
    if args.save_scores or getattr(args, "save_signed_gradient", False):
        payload["tensor_stds"] = result.tensor_stds
    if getattr(args, "save_signed_gradient", False):
        payload["signed_mean_gradient"] = result.signed_mean_gradient
    del result, values
    started = report_cost("coordinate_selection", started)
    if not profile_only:
        print(json.dumps({"phase": "write_bank", "path": str(args.output)}), flush=True)
        save_bank(args.output, payload)
        report_cost("archive", started)
    if profile:
        print(json.dumps({"phase": "cost_profile", "phases": phase_costs,
                          "archive_bytes": None if profile_only else args.output.stat().st_size}), flush=True)
    print(json.dumps({"bank": None if profile_only else str(args.output),
                      "scored": sum(x.numel() for x in parameters.values()),
                      "set_coordinates": sum(x.numel() for x in top.values()),
                      "spa_coordinates": sum(x.numel() for x in bottom.values())}))
