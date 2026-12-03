from contextlib import ExitStack
import json
import random
import re

import torch

from ..identification import compute_nc_msi, matrix_parameters
from ..identification.nc_msi import prepare_gradient_indices
from ..interventions import safety_enhancement_tuning, safety_preserving_adaptation
from ..interventions.spa import ce_safety_gradient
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
    online_settings = settings.copy()
    online_budget = getattr(args, "online_jd_budget", None)
    jd_max_new_tokens = getattr(args, "jd_max_new_tokens", None)
    safety_objective = getattr(args, "safety_objective", "jd")
    safety_interval = getattr(args, "safety_refresh_interval", 1)
    safety_ema_decay = getattr(args, "safety_ema_decay", 0.0)
    adaptive_max_age = getattr(args, "adaptive_refresh_max_age", 0)
    state_dtype = getattr(args, "state_dtype", "fp32")
    reuse_bank_gradient = (
        args.command == "spa"
        and safety_objective == "jd"
        and safety_interval == 0
        and adaptive_max_age == 0
        and "signed_mean_gradient" in bank
    )

    if args.command == "spa":
        if not (0.0 <= safety_ema_decay < 1.0):
            raise ValueError("The safety EMA decay must lie in [0, 1).")
        if adaptive_max_age < 0:
            raise ValueError("The adaptive refresh max age must be nonnegative.")
        if online_budget is not None:
            if safety_objective != "jd" or settings["method"] != "jd":
                raise ValueError("An online JD budget requires a JD bank and JD safety objective.")
            online_k, online_n, online_b = online_budget
            if not (1 <= online_k <= settings["k"] and 1 <= online_n <= settings["n"]
                    and 1 <= online_b <= settings["b"]):
                raise ValueError("The online JD budget must have K, N, B >= 1 and stay within the bank budgets.")
            online_settings.update(k=online_k, n=online_n, b=online_b)
        if jd_max_new_tokens is not None:
            if jd_max_new_tokens < 1 or jd_max_new_tokens > settings["max_new_tokens"]:
                raise ValueError("--jd-max-new-tokens must be positive and not exceed the bank length.")
            online_settings["max_new_tokens"] = jd_max_new_tokens
        if safety_objective == "small-ce":
            if args.safety_data is None:
                raise ValueError("SPA with small-ce requires --safety-data.")
            if not 1 <= args.safety_batch_size <= 100:
                raise ValueError("The safety batch size must be between 1 and 100.")
            if safety_interval != 1:
                raise ValueError("Small-ce refreshes before every optimizer update.")
            refresh_rows = read_rows(args.safety_data, args.modality, training=True,
                                     limit=100, sample_seed=args.seed)
        elif not reuse_bank_gradient:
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
            summary = {key: row[key] for key in ("step", "loss", "changed_coordinates")}
            if "safety_gradient_age" in row:
                summary["safety_gradient_age"] = row["safety_gradient_age"]
            print(json.dumps(summary), flush=True)

    candidate_ids = {id(p) for p in parameters.values()}
    excluded = [p for p in model.parameters() if p.requires_grad and id(p) not in candidate_ids]

    kwargs = dict(steps=args.steps, grad_accum=args.grad_accum, lr=args.lr, seed=args.seed,
                  weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio, on_step=report)
    accumulate_on_device = True
    with ExitStack() as restore_grads:
        for param in excluded:
            param.requires_grad_(False)
            restore_grads.callback(param.requires_grad_, True)

        if args.command == "set":
            safety_enhancement_tuning(model, selection, rows, target.sample_loss, **kwargs)
        else:
            if selection.keys() - parameters.keys():
                raise ValueError("The SPA selection references unknown candidate parameters.")
            selection = {
                name: indices.to(device=parameters[name].device,
                                 dtype=torch.int32 if parameters[name].numel() <= (1 << 31) - 1 else torch.int64)
                for name, indices in selection.items()
            }
            if reuse_bank_gradient:
                grad_dtype = torch.bfloat16 if state_dtype == "bf16" else torch.float32
                bank_grads = bank["signed_mean_gradient"]
                fixed_safety = {
                    name: bank_grads[name].detach().reshape(-1).index_select(
                        0, indices.to(bank_grads[name].device)
                    ).to(device=parameters[name].device, dtype=grad_dtype)
                    for name, indices in selection.items()
                }
                safety_preserving_adaptation(
                    model, selection, rows, target.sample_loss,
                    signed_safety_gradient=fixed_safety,
                    selected_safety_gradient=True,
                    bounded_rounding_repair=getattr(args, "bounded_rounding_repair", False),
                    state_dtype=state_dtype,
                    safety_refresh_interval=0,
                    **kwargs,
                )
            elif safety_objective == "small-ce":
                def refresh(step):
                    return ce_safety_gradient(
                        parameters, selection, refresh_rows, target.sample_loss,
                        batch_size=args.safety_batch_size, seed=args.seed, step=step,
                    )

                safety_preserving_adaptation(
                    model, selection, rows, target.sample_loss, refresh_safety_gradient=refresh,
                    selected_safety_gradient=True,
                    bounded_rounding_repair=getattr(args, "bounded_rounding_repair", False),
                    state_dtype=state_dtype,
                    safety_refresh_interval=safety_interval,
                    safety_ema_decay=safety_ema_decay,
                    adaptive_refresh_max_age=adaptive_max_age, **kwargs,
                )
            else:
                objective_holder = [judged_objective(target, args, online_settings)]
                accumulation_mode = getattr(args, "safety_grad_accumulation", "auto")
                accumulate_on_device = accumulation_mode != "cpu"
                refresh_indices = prepare_gradient_indices(parameters, selection)

                def release_judge():
                    objective_holder[0] = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                def refresh(step):
                    nonlocal accumulate_on_device
                    step_seed = online_settings["seed"] + step
                    step_rows = refresh_rows
                    if online_settings["n"] < len(refresh_rows):
                        step_rows = random.Random(step_seed).sample(refresh_rows, online_settings["n"])
                    while True:
                        try:
                            result = compute_nc_msi(
                                model, step_rows, objective_holder[0], parameters=parameters,
                                k=online_settings["k"], gamma=online_settings["gamma"], seed=step_seed,
                                retain_scores=False, gradient_indices=refresh_indices,
                                accumulate_on_device=accumulate_on_device,
                                return_device_gradients=accumulate_on_device,
                            )
                            return result.signed_mean_gradient
                        except torch.OutOfMemoryError:
                            if accumulation_mode != "auto" or not accumulate_on_device:
                                raise
                        accumulate_on_device = False

                safety_preserving_adaptation(
                    model, selection, rows, target.sample_loss, refresh_safety_gradient=refresh,
                    selected_safety_gradient=True,
                    bounded_rounding_repair=getattr(args, "bounded_rounding_repair", False),
                    state_dtype=state_dtype,
                    safety_refresh_interval=safety_interval,
                    safety_ema_decay=safety_ema_decay,
                    adaptive_refresh_max_age=adaptive_max_age,
                    on_initial_refresh_done=release_judge,
                    **kwargs,
                )

    provenance = {"method": args.command, "target": bank["target"], "attribution": settings,
                  "bank_sha256": file_sha256(args.bank), "data_sha256": file_sha256(args.data),
                  "seed": args.seed, "grad_accum": args.grad_accum}
    if args.command == "spa":
        provenance["safety_objective"] = safety_objective
        provenance["safety_refresh_interval"] = safety_interval
        provenance["state_dtype"] = state_dtype
        provenance["bounded_rounding_repair"] = getattr(args, "bounded_rounding_repair", False)
        provenance["safety_grad_accumulation"] = "bank" if reuse_bank_gradient else ("device" if accumulate_on_device else "cpu")
        if safety_objective == "small-ce":
            provenance.update(safety_data_sha256=file_sha256(args.safety_data),
                              safety_pool_size=len(refresh_rows), safety_batch_size=args.safety_batch_size)
        elif not reuse_bank_gradient:
            provenance["online_attribution"] = online_settings
    save_model(args.output, target, metrics, provenance)
    print(json.dumps({"checkpoint": str(args.output)}))
