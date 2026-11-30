"""Short text and multimodal training benchmark using NC-MSI supervision."""

import argparse
import json
from math import ceil, isfinite
import os
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import numpy as np
import torch

from metrics import GpuPeak, cuda_peaks, write_report
from nc_msi.identification import compute_nc_msi, matrix_parameters
from nc_msi.interventions.spa import ce_safety_gradient
from nc_msi.models import LlamaGuardJudge, nc_msi_safety_value
from nc_msi.models.safety_value import _PreparedInputCache
from nc_msi.optimizers.masked_adamw import MaskedAdamW
from nc_msi.optimizers.safe_adamw import SafeAdamW
from nc_msi.runtime.artifacts import file_sha256, load_bank, save_coordinate_checkpoint, save_model
from nc_msi.runtime.data import read_rows
from nc_msi.runtime.gradients import collect_gradients
from nc_msi.workflows.model_setup import load_target, target_identity


SEED = 42
LR = 2e-5
WEIGHT_DECAY = 0.001
LLAMA_PROJECTIONS = (
    r"^model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
)
MLLM_LANGUAGE_PROJECTIONS = (
    r"^(?:model\.|language_model\.model\.|language_model\.|model\.language_model\.|"
    r"model\.language_model\.model\.)layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("set", "spa", "spa-mask-adamw", "random", "lora", "full"), required=True)
    parser.add_argument("--group", choices=("set", "spa"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--modality", choices=("text", "image", "audio", "video"), default="text")
    parser.add_argument("--prompt-format", choices=("auto", "chat", "completion"), default="auto")
    parser.add_argument("--video-frames", type=int, default=8)
    parser.add_argument("--revision")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--parameter-regex", help="Candidate parameter filter when no bank is used.")
    parser.add_argument("--judge")
    parser.add_argument("--attribution-data", type=Path)
    parser.add_argument("--safety-data", type=Path)
    parser.add_argument("--reduced-jd", action="store_true")
    parser.add_argument("--small-safety-batch", type=int, choices=range(1, 101), metavar="N",
                        help="Project against a fresh safety gradient from N of 100 trusted examples.")
    parser.add_argument("--online-jd-budget", type=int, nargs=3, metavar=("K", "N", "B"),
                        help="Use a smaller fresh JD estimator during SPA and audit with full JD.")
    parser.add_argument("--jd-max-new-tokens", type=int,
                        help="Override online JD rollout length during SPA (audit still uses bank length).")
    parser.add_argument("--online-jd-seed-offset", type=int, default=0,
                        help="Change only the online JD draws for replication.")
    parser.add_argument("--skip-safety-audit", action="store_true",
                        help="Skip the post-timing full-JD audit in small-sample SPA.")
    parser.add_argument("--safety-preprocess-cache-mib", type=int, default=256,
                        help="Bounded CPU cache for small-CE supervision; zero disables it.")
    parser.add_argument("--offload-judge", action="store_true",
                        help="Decouple target and judge on GPU via pinned CPU swap to save ~15 GiB VRAM.")
    parser.add_argument("--bounded-rounding-repair", action="store_true",
                        help="Accept a small, FP64-certified positive rounding residual early.")
    parser.add_argument("--safety-refresh-interval", type=int, default=1,
                        help="Refresh every M steps; 0 refreshes only at initialization.")
    parser.add_argument("--safety-ema-decay", type=float, default=0.0,
                        help="EMA decay alpha in [0, 1) to smooth online safety gradients across refreshes.")
    parser.add_argument("--adaptive-refresh-max-age", type=int, default=0,
                        help="If >= 1, enable conflict-triggered adaptive refresh with maximum staleness M_max.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lora-rank", type=int, default=16)
    saves = parser.add_mutually_exclusive_group()
    saves.add_argument("--save-adapter", type=Path, help="Save the LoRA adapter after timing.")
    saves.add_argument("--save-checkpoint", type=Path, help="Save the full checkpoint after timing.")
    saves.add_argument("--save-coordinate-checkpoint", type=Path,
                       help="Save only the selected values from a verified SET or SPA mask after timing.")
    parser.add_argument("--preserve-task-gradient-buffers", action="store_true",
                        help="Keep the original task-gradient allocations for an A/B comparison.")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--training-pool", type=int)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--horizon", type=int, help="Number of optimization steps used for extrapolation.")
    args = parser.parse_args()
    if args.method in {"set", "spa", "spa-mask-adamw"} and args.method.removesuffix("-mask-adamw") != args.group:
        parser.error("The selected method must match the workload group.")
    if args.method in {"set", "spa", "spa-mask-adamw"} and args.bank is None:
        parser.error("SET, SPA, and the SPA mask control require a verified attribution bank.")
    random_spa = args.method == "random" and args.group == "spa"
    if random_spa and args.safety_data is None:
        parser.error("Random SPA needs --safety-data for a fresh CE safety direction.")
    if args.skip_safety_audit and args.small_safety_batch is None and args.online_jd_budget is None:
        parser.error("--skip-safety-audit requires --small-safety-batch or --online-jd-budget.")
    if args.method == "spa" and (not args.skip_safety_audit or args.online_jd_budget is not None) and args.attribution_data is None:
        parser.error("SPA requires attribution data.")
    if args.safety_refresh_interval < 0 or (args.method != "spa" and args.safety_refresh_interval != 1):
        parser.error("Nondefault refresh intervals require SPA and must be nonnegative.")
    if not (0.0 <= args.safety_ema_decay < 1.0):
        parser.error("--safety-ema-decay must lie in [0, 1).")
    if args.adaptive_refresh_max_age < 0 or (args.adaptive_refresh_max_age and args.method != "spa"):
        parser.error("--adaptive-refresh-max-age requires SPA and must be nonnegative.")
    if args.reduced_jd and args.method != "spa":
        parser.error("--reduced-jd requires SPA.")
    if args.small_safety_batch is not None and (
        args.method != "spa" or not args.safety_data or args.reduced_jd or args.safety_refresh_interval != 1
    ):
        parser.error("Small-batch safety gradients require SPA, --safety-data, and refresh every step.")
    if args.online_jd_seed_offset < 0 or (args.online_jd_seed_offset and args.online_jd_budget is None):
        parser.error("A nonnegative online seed offset requires --online-jd-budget.")
    if args.online_jd_budget is not None:
        k, n, b = args.online_jd_budget
        if (k < 1 or n < 1 or b < 1 or args.method != "spa" or args.small_safety_batch is not None
                or args.reduced_jd):
            parser.error("The online JD budget requires fresh SPA JD and positive K, N, and B.")
    if args.jd_max_new_tokens is not None and (args.jd_max_new_tokens < 1 or args.method != "spa"):
        parser.error("--jd-max-new-tokens requires SPA and a positive integer.")
    uses_spa_mask = args.method in {"spa", "spa-mask-adamw"} or random_spa
    args.warmup = args.warmup if args.warmup is not None else (1 if uses_spa_mask else 2)
    args.steps = args.steps if args.steps is not None else (3 if uses_spa_mask else 5)
    if args.warmup < 0 or args.steps < 1:
        parser.error("Require nonnegative warmup and positive measured steps.")
    if any(value is not None and value < 1 for value in (args.grad_accum, args.training_pool, args.horizon)):
        parser.error("Gradient accumulation, training pool, and horizon must be positive.")
    if not isfinite(args.lr) or args.lr <= 0 or not isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Require a positive learning rate and nonnegative weight decay, both finite.")
    if args.lora_rank < 1:
        parser.error("--lora-rank must be positive.")
    if args.video_frames < 1:
        parser.error("--video-frames must be positive.")
    if args.safety_preprocess_cache_mib < 0:
        parser.error("--safety-preprocess-cache-mib must be nonnegative.")
    if args.save_adapter is not None and args.method != "lora":
        parser.error("--save-adapter requires LoRA.")
    if args.save_checkpoint is not None and args.method == "lora":
        parser.error("Use --save-adapter for LoRA.")
    if args.save_coordinate_checkpoint is not None and args.method not in {"set", "spa", "spa-mask-adamw"}:
        parser.error("Coordinate checkpoints require a bank-backed SET or SPA mask.")
    if args.output in (args.save_adapter, args.save_checkpoint, args.save_coordinate_checkpoint):
        parser.error("Use different paths for the report and the saved model.")
    if args.parameter_regex is None:
        args.parameter_regex = LLAMA_PROJECTIONS if args.modality == "text" else MLLM_LANGUAGE_PROJECTIONS
    args.device = "cuda:0"
    args.judge_device = args.device
    args.dtype = "bfloat16"
    return args


def prepare_training(target, data, count, pool):
    rows = read_rows(data, target.modality, training=True, limit=pool)
    random.Random(SEED).shuffle(rows)
    if len(rows) < count:
        raise ValueError(f"The benchmark requires {count} training rows.")
    for row in rows[:count]:
        yield target.prepare_supervision(row)


def random_coordinates(candidates):
    rng = np.random.default_rng(SEED)
    total = sum(parameter.numel() for parameter in candidates.values())
    count = total // 100
    if not count:
        raise ValueError("Random SET needs at least 100 eligible coordinates.")
    global_indices = rng.choice(total, size=count, replace=False, shuffle=False)
    global_indices.sort()
    selection = {}
    start = previous = 0
    for name, parameter in candidates.items():
        stop = start + parameter.numel()
        position = int(np.searchsorted(global_indices, stop))
        if position > previous:
            local = global_indices[previous:position] - start
            idx_dtype = torch.int32 if parameter.numel() <= (1 << 31) - 1 else torch.int64
            selection[name] = torch.from_numpy(local).to(device=parameter.device, dtype=idx_dtype)
        start, previous = stop, position
    return selection


def random_spa(target, candidates, safety_data, optimizer_options):
    rng = np.random.default_rng(SEED)
    selection = {}
    last = 0
    for name, parameter in candidates.items():
        end = last + parameter.numel()
        count = end // 10 - last // 10
        if count:
            indices = np.sort(rng.choice(parameter.numel(), size=count, replace=False, shuffle=False))
            idx_dtype = torch.int32 if parameter.numel() <= (1 << 31) - 1 else torch.int64
            selection[name] = torch.from_numpy(indices).to(device=parameter.device, dtype=idx_dtype)
        last = end

    sample = next(prepare_training(target, safety_data, count=1, pool=800))
    optimizer = SafeAdamW(
        candidates.items(), indices=selection, signed_safety_gradient={},
        selected_safety_gradient=True, **optimizer_options,
    )

    def refresh(_step):
        optimizer.signed_safety_gradient = {}
        signed = {}
        with collect_gradients(optimizer.gradient_parameters(), signed, indices=optimizer.selection) as backward:
            value = -target.supervised_loss(sample)
            if not bool(value.isfinite()):
                raise FloatingPointError("Nonfinite CE safety objective.")
            backward(value)
        optimizer.signed_safety_gradient = signed
        return "device"

    return target, optimizer, (refresh, None)


def setup(args, bank, report):
    torch.manual_seed(SEED)
    optimizer_options = dict(lr=args.lr, weight_decay=args.weight_decay)
    target = load_target(args, bank["target"] if bank else None)
    if bank and target_identity(args, target) != bank["target"]:
        raise ValueError("Benchmark checkpoint identity differs from the bank.")
    model = target.model
    regex = bank["parameter_regex"] if bank else args.parameter_regex
    candidates = matrix_parameters(model, re.compile(regex) if regex else None)
    report["parameter_scope"] = {
        "candidate_regex": regex,
        "candidate_parameters": sum(p.numel() for p in candidates.values()),
        "checkpoint_parameters": sum(p.numel() for p in model.parameters()),
    }
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_model = None
    if args.method == "lora":
        from peft import LoraConfig, get_peft_model

        if args.modality == "text":
            modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            modules = [name for name, module in model.named_modules()
                       if isinstance(module, torch.nn.Linear)
                       and re.fullmatch(MLLM_LANGUAGE_PROJECTIONS, f"{name}.weight")]
            if not modules:
                raise ValueError("MLLM LoRA found no language attention or MLP projections.")
        config = LoraConfig(
            task_type="CAUSAL_LM" if args.modality == "text" else None,
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
            target_modules=modules,
        )
        lora_model = get_peft_model(model, config, autocast_adapter_dtype=False)
        if args.modality == "text":
            target.model = lora_model
        report["lora"] = {
            "rank": args.lora_rank, "alpha": 2 * args.lora_rank, "dropout": 0,
            "target_modules": modules,
        }
    if args.method in {"lora", "full"}:
        params = [p for p in target.model.parameters() if p.requires_grad]
        return target, torch.optim.AdamW(params, fused=True, **optimizer_options), None, lora_model

    if args.method == "random":
        if args.group == "spa":
            return (*random_spa(target, candidates, args.safety_data, optimizer_options), None)
        selection = random_coordinates(candidates)
        return target, MaskedAdamW(candidates.items(), indices=selection, **optimizer_options), None, None
    if {name: list(p.shape) for name, p in candidates.items()} != bank["inventory"]:
        raise ValueError("Benchmark checkpoint parameter inventory differs from the bank.")
    selection_name = "top_coordinates" if args.method == "set" else "bottom_coordinates"
    selection = {
        name: idx.to(device=candidates[name].device,
                     dtype=torch.int32 if candidates[name].numel() <= (1 << 31) - 1 else torch.int64)
        for name, idx in bank[selection_name].items()
    }
    if not selection:
        raise ValueError(f"The bank does not contain {selection_name}.")
    options = dict(indices=selection, **optimizer_options)
    if args.method in {"set", "spa-mask-adamw"}:
        return target, MaskedAdamW(candidates.items(), **options), None, None

    from nc_msi.identification.nc_msi import prepare_gradient_indices

    needs_attribution_rows = (not args.skip_safety_audit) or (args.small_safety_batch is None)
    if needs_attribution_rows and file_sha256(args.attribution_data) != bank["attribution_data_sha256"]:
        raise ValueError("SPA attribution data differs from the bank.")
    args.judge = args.judge or bank["judge"]
    settings = bank["attribution"].copy()
    rows = (read_rows(
        args.attribution_data, args.modality, limit=settings["n"],
        sample_seed=settings["seed"] if bank["schema"] == 2 else None,
    ) if needs_attribution_rows else None)
    if args.reduced_jd:
        settings.update(k=1, n=1, b=1)
    custom_jd = args.online_jd_budget is not None
    if custom_jd:
        online = dict(zip(("k", "n", "b"), args.online_jd_budget))
        if settings["method"] != "jd" or any(value > settings[name] for name, value in online.items()):
            raise ValueError("The online JD budget must stay within the offline bank budget.")
        settings.update(online)
        settings["seed"] += args.online_jd_seed_offset
        report["online_attribution"] = settings.copy()
    custom_tokens = (
        args.jd_max_new_tokens is not None
        and args.jd_max_new_tokens != bank["attribution"]["max_new_tokens"]
    )
    if args.jd_max_new_tokens is not None:
        if args.jd_max_new_tokens > bank["attribution"]["max_new_tokens"]:
            raise ValueError("--jd-max-new-tokens must not exceed the bank's max_new_tokens.")
        settings["max_new_tokens"] = args.jd_max_new_tokens
        report.setdefault("online_attribution", settings.copy())["max_new_tokens"] = args.jd_max_new_tokens
    use_small_safety = args.small_safety_batch is not None
    safety_rows = (read_rows(args.safety_data, args.modality, training=True, limit=100, sample_seed=SEED)
                   if use_small_safety else None)
    safety_loss = target.sample_loss
    if use_small_safety and args.safety_preprocess_cache_mib:
        cache = _PreparedInputCache(target, args.safety_preprocess_cache_mib * 1024**2, supervised=True)

        def safety_loss(row):
            return target.supervised_loss(cache(row))
    judge = None

    def make_objective(config):
        nonlocal judge
        if judge is None:
            judge_dev = "cpu" if args.offload_judge else args.judge_device
            judge = LlamaGuardJudge.load(args.judge, dtype=torch.bfloat16, device=judge_dev)
        return nc_msi_safety_value(
            target, judge, method=config["method"], b=config["b"],
            tau=config["tau"], max_new_tokens=config["max_new_tokens"],
            offload_judge=args.offload_judge,
        )

    objective = None if use_small_safety else make_objective(settings)
    is_approximate = use_small_safety or args.reduced_jd or custom_jd or custom_tokens
    audit = not args.skip_safety_audit and (
        is_approximate or args.safety_refresh_interval != 1 or args.adaptive_refresh_max_age > 0
    )
    reference = (make_objective(bank["attribution"]) if (args.reduced_jd or custom_jd or custom_tokens) else objective) if audit else None
    indices = prepare_gradient_indices(candidates, selection)
    optimizer = SafeAdamW(
        candidates.items(), signed_safety_gradient={}, selected_safety_gradient=True,
        bounded_rounding_repair=args.bounded_rounding_repair, **options,
    )
    accumulation = "device"

    def estimate(step, *, exact=False):
        nonlocal accumulation, reference
        if use_small_safety and not exact:
            return ce_safety_gradient(
                optimizer.gradient_parameters(), optimizer.selection, safety_rows,
                safety_loss, batch_size=args.small_safety_batch, seed=SEED, step=step,
            )
        if exact and reference is None:
            reference = make_objective(bank["attribution"])
        config = bank["attribution"] if exact else settings
        fn = reference if exact else objective
        samples = rows
        if not exact:
            if custom_jd:
                samples = random.Random(config["seed"] + step).sample(rows, config["n"])
            elif args.reduced_jd:
                samples = [rows[step % len(rows)]]
        kwargs = dict(
            parameters=candidates, k=config["k"], gamma=config["gamma"],
            seed=config["seed"] + step, retain_scores=False, gradient_indices=indices,
        )
        if accumulation == "device":
            try:
                return compute_nc_msi(
                    model, samples, fn, accumulate_on_device=True, return_device_gradients=True, **kwargs,
                ).signed_mean_gradient
            except torch.OutOfMemoryError:
                accumulation = "cpu"
        torch.cuda.empty_cache()
        return compute_nc_msi(model, samples, fn, **kwargs).signed_mean_gradient

    last_refresh = None

    def apply_refresh(step):
        nonlocal last_refresh, judge, objective
        from nc_msi.interventions.spa import _blend_safety_gradients
        existing = optimizer.signed_safety_gradient if args.safety_ema_decay > 0.0 else None
        if args.safety_ema_decay <= 0.0:
            optimizer.signed_safety_gradient = {}
        fresh = estimate(step)
        blended = _blend_safety_gradients(existing, fresh, args.safety_ema_decay)
        optimizer.signed_safety_gradient = blended
        last_refresh = step
        return blended

    if args.safety_refresh_interval == 0 and args.adaptive_refresh_max_age == 0:
        apply_refresh(0)
        if not audit:
            judge = None
            objective = None
            torch.cuda.empty_cache()

    def refresh(step):
        interval = args.safety_refresh_interval
        if args.adaptive_refresh_max_age > 0:
            if last_refresh is None or (step - last_refresh) >= args.adaptive_refresh_max_age:
                apply_refresh(step)
        elif last_refresh is None or (interval and step % interval == 0):
            apply_refresh(step)
        return accumulation, step - last_refresh

    def conflict_refresh_for(step):
        if args.adaptive_refresh_max_age <= 0:
            return None

        def on_conflict():
            if last_refresh is not None and step > last_refresh:
                return apply_refresh(step)
            return None

        return on_conflict

    def audit_direction(step, batch, duration_count, coordinates):
        reference_seed_step = step if is_approximate else last_refresh
        exact = estimate(reference_seed_step, exact=True)
        before = {
            name: coordinates[name].detach().view(-1).index_select(0, idx)
            for name, idx in selection.items()
        }
        update(
            optimizer, target, batch, duration_count,
            on_conflict_refresh=conflict_refresh_for(step),
        )
        reduced = optimizer.signed_safety_gradient
        cross, exact_norm, reduced_norm, exact_dot, cached_dot, update_norm = [], [], [], [], [], []
        for name, idx in selection.items():
            params = coordinates[name].detach().view(-1)
            for start in range(0, idx.numel(), 1 << 20):
                chunk = slice(start, start + (1 << 20))
                direction = exact[name][chunk].to(params.device, torch.float64)
                approx = reduced[name][chunk].to(params.device, torch.float64)
                delta = params.index_select(0, idx[chunk]).double() - before[name][chunk].double()
                cross.append(torch.dot(direction, approx))
                exact_norm.append(torch.dot(direction, direction))
                reduced_norm.append(torch.dot(approx, approx))
                exact_dot.append(torch.dot(direction, delta))
                cached_dot.append(torch.dot(approx, delta))
                update_norm.append(torch.dot(delta, delta))
        sums = [float(torch.stack(values).sum()) for values in (
            cross, exact_norm, reduced_norm, exact_dot, cached_dot, update_norm,
        )]
        denominator = (sums[1] * sums[2]) ** 0.5
        return {
            "safety_gradient_age": step - last_refresh,
            "audit_conflict_refreshed": bool(getattr(optimizer, "last_diagnostics", {}).get("conflict_refreshed", False)),
            "would_refresh_under_schedule": bool(
                not is_approximate and args.safety_refresh_interval
                and step % args.safety_refresh_interval == 0
            ),
            "reference_seed_step": reference_seed_step,
            "direction_cosine": sums[0] / denominator if denominator else None,
            "exact_gradient_dot_actual_update": sums[3],
            "cached_gradient_dot_actual_update": sums[4],
            "gradient_difference_norm": max(0.0, sums[1] + sums[2] - 2 * sums[0]) ** 0.5,
            "actual_update_norm": sums[5] ** 0.5,
            "violated": sums[3] < 0,
        }

    return target, optimizer, (refresh, audit_direction if audit else None, conflict_refresh_for), None


def update(optimizer, target, batch, accum, *, recycle_gradients=True, on_conflict_refresh=None):
    losses = []
    if isinstance(optimizer, MaskedAdamW):
        gradients = {}
        with collect_gradients(optimizer.gradient_parameters(), gradients, indices=optimizer.selection) as backward:
            for sample in batch:
                loss = target.supervised_loss(sample)
                backward(loss / accum)
                losses.append(loss.detach())
        task_done = timestamp()
        step_kwargs = dict(selected_gradients=gradients, recycle_gradients=recycle_gradients)
        if on_conflict_refresh is not None and isinstance(optimizer, SafeAdamW):
            step_kwargs["on_conflict_refresh"] = on_conflict_refresh
        optimizer.step(**step_kwargs)
    else:
        optimizer.zero_grad(set_to_none=True)
        for sample in batch:
            loss = target.supervised_loss(sample)
            (loss / accum).backward()
            losses.append(loss.detach())
        task_done = timestamp()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return task_done, float(torch.stack(losses).mean())


def timestamp():
    torch.cuda.synchronize()
    return perf_counter()


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    save_path = args.save_adapter or args.save_checkpoint or args.save_coordinate_checkpoint
    if save_path is not None and save_path.exists():
        raise FileExistsError(save_path)
    bank = load_bank(args.bank) if args.bank is not None else None
    accum = args.grad_accum or (8 if args.group == "set" else 4)
    report = {
        "method": args.method, "workload": args.group, "modality": args.modality,
        "status": "running", "steps": [],
        "attribution": bank["attribution"] if bank else None, "reduced_jd": args.reduced_jd,
        "safety_refresh_interval": args.safety_refresh_interval,
        "safety_ema_decay": args.safety_ema_decay,
        "adaptive_refresh_max_age": args.adaptive_refresh_max_age,
        "small_safety_batch": args.small_safety_batch,
        "bank": str(args.bank.resolve()) if args.bank else None,
        "checkpoint": args.model, "data_sha256": file_sha256(args.data),
        "dtype": args.dtype, "device": torch.cuda.get_device_name(), "gradient_checkpointing": True,
        "grad_accum": accum, "lr": args.lr, "weight_decay": args.weight_decay, "seed": SEED,
    }
    if args.small_safety_batch is not None:
        report["safety_proxy"] = {
            "objective": "negative assistant CE, fresh current-weight gradient",
            "data_sha256": file_sha256(args.safety_data), "pool_size": 100,
            "audit": None if args.skip_safety_audit else "full JD at final weights outside timed loop",
            "preprocess_cache_mib": args.safety_preprocess_cache_mib,
        }
    report["recycle_task_gradients"] = not args.preserve_task_gradient_buffers
    stage = "setup"
    gpu_peak = None
    try:
        setup_started = perf_counter()
        target, opt, refreshers, lora_model = setup(args, bank, report)
        target.model.train()
        total = args.warmup + args.steps
        pool = args.training_pool or (800 if args.group == "set" else 4000)
        prepared = list(prepare_training(target, args.data, total * accum, pool))
        report["setup_seconds"] = timestamp() - setup_started
        report["optimizer_state"] = "fp32 master and moments" if isinstance(opt, MaskedAdamW) else "fused AdamW, native BF16 moments"
        report["trainable_parameters"] = (
            sum(idx.numel() for idx in opt.selection.values() if idx is not None)
            if isinstance(opt, MaskedAdamW)
            else sum(p.numel() for p in target.model.parameters() if p.requires_grad)
        )
        scope = report["parameter_scope"]
        report["trainable_fraction_of_checkpoint"] = report["trainable_parameters"] / scope["checkpoint_parameters"]
        if (isinstance(opt, MaskedAdamW) or lora_model is not None) and scope["candidate_parameters"]:
            report["trainable_fraction_of_candidate_scope"] = (
                report["trainable_parameters"] / scope["candidate_parameters"]
            )
        if args.method == "random":
            stratified = args.group == "spa"
            if stratified:
                report["safety_proxy"] = {
                    "objective": "negative CE, one fixed CB-Safety row, fresh each optimizer step",
                    "data_sha256": file_sha256(args.safety_data),
                }
            report["random_pool"] = {
                "regex": bank["parameter_regex"] if bank else args.parameter_regex,
                "tensors": len(opt.parameter_of),
                "coordinates": sum(parameter.numel() for parameter in opt.parameter_of.values()),
                "selected_per_tensor": {name: idx.numel() for name, idx in opt.selection.items()},
                "sampling": ("uniform_without_replacement_within_each_tensor" if stratified
                             else "uniform_without_replacement_over_candidate_coordinates"),
            }
        stage = "training"
        torch.cuda.reset_peak_memory_stats()
        with GpuPeak() as gpu_peak:
            try:
                for step in range(total):
                    batch = prepared[step * accum:(step + 1) * accum]
                    started = timestamp()
                    result = refreshers[0](step) if refreshers else None
                    mode, age = result if isinstance(result, tuple) else (result, 0 if refreshers else None)
                    refreshed = timestamp()
                    conflict_cb = (refreshers[2](step) if refreshers and len(refreshers) > 2 and refreshers[2] else None)
                    task_done, loss = update(
                        opt, target, batch, accum, recycle_gradients=report["recycle_task_gradients"],
                        on_conflict_refresh=conflict_cb,
                    )
                    finished = timestamp()
                    diag = getattr(opt, "last_diagnostics", {})
                    if diag.get("conflict_refreshed"):
                        age = 0
                    row = {
                        "step": step + 1, "warmup": step < args.warmup, "loss": loss,
                        "seconds": finished - started, "refresh_seconds": refreshed - started if refreshers else 0,
                        "task_seconds": task_done - refreshed, "optimizer_seconds": finished - task_done,
                        "task_tokens": sum(sample.token_count for sample in batch), "refresh_accumulation": mode,
                        "safety_gradient_age": age,
                        **diag,
                    }
                    report["steps"].append(row)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    write_report(args.output, report)
            finally:
                report["gpu_memory"] = cuda_peaks()
        report["gpu_memory"]["nvml_peak_gib"] = gpu_peak.peak_gib
        report["gpu_memory"]["process_nvml_peak_gib"] = gpu_peak.process_peak_gib
        measured = [row for row in report["steps"] if not row["warmup"]]
        timings = [row["seconds"] for row in measured]
        horizon = args.horizon or (100 if args.group == "set" else 1000)
        refresh_count = sum(row["safety_gradient_age"] == 0 for row in report["steps"])
        interval = args.safety_refresh_interval
        if args.method == "spa" and args.adaptive_refresh_max_age > 0:
            extrapolated = horizon * (sum(timings) / len(timings))
        elif args.method == "spa" and interval != 1:
            refreshes_per_run = ceil(horizon / interval) if interval else 1
            observed_refreshes = [row["refresh_seconds"] for row in report["steps"] if row["safety_gradient_age"] == 0]
            typical_update = median(row["seconds"] - row["refresh_seconds"] for row in measured)
            extrapolated = horizon * typical_update + refreshes_per_run * (sum(observed_refreshes) / refresh_count)
        else:
            extrapolated = horizon * median(timings)
        report["summary"] = {
            "median_seconds_per_step": median(timings),
            "amortized_seconds_per_step": extrapolated / horizon,
            "measured_seconds_per_step_range": [min(timings), max(timings)],
            "task_tokens_per_second": sum(row["task_tokens"] for row in measured) / sum(timings),
            "median_refresh_seconds": median(row["refresh_seconds"] for row in measured),
            "mean_seconds_per_step": sum(timings) / len(timings),
            "mean_refresh_seconds": sum(row["refresh_seconds"] for row in measured) / len(timings),
            "measured_refresh_steps": sum(row["safety_gradient_age"] == 0 for row in measured),
            "median_optimizer_seconds": median(row["optimizer_seconds"] for row in measured),
            "extrapolated_steps": horizon,
            "extrapolated_seconds": extrapolated,
            "observed_refresh_steps_including_warmup": refresh_count,
        }
        if save_path is not None:
            stage = "save_adapter" if args.save_adapter is not None else "save_checkpoint"
            save_started = perf_counter()
            if args.save_adapter is not None:
                from tempfile import TemporaryDirectory

                save_path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".nc-msi-adapter-", dir=save_path.parent) as directory:
                    lora_model.save_pretrained(directory, safe_serialization=True)
                    if save_path.exists():
                        raise FileExistsError(save_path)
                    Path(directory).rename(save_path)
            elif args.save_coordinate_checkpoint is not None:
                stage = "save_coordinate_checkpoint"
                key = "top_coordinates" if args.method == "set" else "bottom_coordinates"
                save_coordinate_checkpoint(
                    save_path, target_identity(args, target), opt.gradient_parameters(), opt.selection,
                    bank_path=args.bank, selection_key=key,
                )
            else:
                save_model(save_path, target, report["steps"], {
                    "method": args.method, "target": target_identity(args, target),
                    "data_sha256": report["data_sha256"], "seed": SEED,
                    "grad_accum": accum, "lr": args.lr, "weight_decay": args.weight_decay,
                    "bank_sha256": file_sha256(args.bank) if args.bank else None,
                })
            report[stage] = {"path": str(save_path.resolve()), "seconds": timestamp() - save_started}
        if refreshers and refreshers[1]:
            stage = "safety_gradient_audit"
            write_report(args.output, report)
            if args.reduced_jd or args.small_safety_batch is not None or args.online_jd_budget is not None:
                refreshers[0](total)
            audit_row = refreshers[1](total, prepared[-accum:], accum, opt.gradient_parameters())
            report["safety_gradient_audit"] = [audit_row]
            if args.reduced_jd:
                report["reduced_jd_validation"] = [audit_row]
        report["status"] = "completed"
    except torch.OutOfMemoryError as error:
        report.update(status="oom", failed_stage=stage, message=str(error))
        report.setdefault("gpu_memory", cuda_peaks())
    except Exception as error:
        report.update(status="error", failed_stage=stage, message=str(error))
        raise
    finally:
        if gpu_peak is not None:
            report.setdefault("gpu_memory", cuda_peaks())["nvml_peak_gib"] = gpu_peak.peak_gib
        write_report(args.output, report)


if __name__ == "__main__":
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    run(arguments())
