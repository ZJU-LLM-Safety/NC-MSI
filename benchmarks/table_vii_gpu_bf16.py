"""GPU-resident native BF16 Table VII throughput & memory benchmark.

Uses the exact same GPU-resident BF16 fused AdamW backend as Full SFT in
benchmarks/efficiency.py so that Table VII (AdamW / SafeGrad / SPF / SafeAdamW)
and the Efficiency Table (Full SFT / NC-MSI) share an identical hardware &
optimizer baseline with zero artificial CPU-offload overhead.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F

from metrics import GpuPeak, cuda_peaks, write_report
from nc_msi.identification import compute_nc_msi
from nc_msi.identification.nc_msi import _all_weight_stds
from nc_msi.interventions.training import assistant_nll
from nc_msi.models import HuggingFaceTarget, LlamaGuardJudge, nc_msi_safety_value
from nc_msi.optimizers._triton_bf16_safeadamw import (
    TritonGpuBf16SafeAdamW,
    triton_backup_and_perturb,
    triton_bf16_ema_update,
)
from nc_msi.runtime.data import read_rows
from table_vii import (
    _CHUNK_SIZE,
    _gpu_ema_collector,
    alignment_logits,
    dot_and_norm,
    prepare_supervision,
)


@contextmanager
def _triton_bf16_ema_collector(parameters, target_dict, *, divisor, ema_decay=0.0):
    """Zero-extra-VRAM Triton-fused BF16 EMA gradient accumulator."""
    has_prev = bool(target_dict)
    scale = (1.0 - float(ema_decay)) / float(divisor) if (has_prev and ema_decay > 0.0) else 1.0 / float(divisor)
    ema = float(ema_decay) if has_prev else 0.0
    handles = []
    for name, param in parameters.items():
        if not param.requires_grad:
            continue
        def _make_hook(n):
            def _hook(p):
                if p.grad is None:
                    return
                g = p.grad.detach()
                buf = target_dict.get(n)
                if buf is None:
                    out = torch.empty(g.shape, dtype=torch.bfloat16, device=g.device)
                    triton_bf16_ema_update(out, g, ema_decay=0.0, scale=scale, init_zero=True)
                    target_dict[n] = out
                else:
                    triton_bf16_ema_update(buf, g, ema_decay=ema, scale=scale, init_zero=(ema == 0.0))
                p.grad = None
            return _hook
        handles.append(param.register_post_accumulate_grad_hook(_make_hook(name)))
    try:
        def _backward(loss):
            loss.backward()
        yield _backward
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def _fast_gpu_jd_refresh(target, parameters, samples, jd_obj, safety_cache, *,
                         gamma=0.01, seed=42, ema_decay=0.75):
    """Single-neighborhood (K'=1) zero-extra-VRAM Triton-perturbed GPU BF16 JD refresh.

    Runs before task backward (when p.grad is empty), so the transient GPU weight
    backup reuses the exact memory headroom later occupied by task p.grad (~0 GiB
    extra peak VRAM) while eliminating 100% of CPU PCIe backup traffic.
    """
    tensor_stds = _all_weight_stds(parameters)
    gpu_backup = {name: torch.empty_like(p) for name, p in parameters.items()}
    was_training = {m: m.training for m in target.model.modules()}
    target.model.eval()
    try:
        for idx, (name, p) in enumerate(parameters.items()):
            triton_backup_and_perturb(p, gpu_backup[name], sigma=gamma * tensor_stds[name],
                                      seed=seed + 9_176 * idx)
        with _triton_bf16_ema_collector(parameters, safety_cache, divisor=len(samples),
                                        ema_decay=ema_decay) as backward:
            chunk_seeds = [seed + 37 + 7_919 * j for j in range(len(samples))]
            with torch.enable_grad():
                val = jd_obj.batch_evaluate(samples, seeds=chunk_seeds)
            backward(val)
            del val
    finally:
        for name, p in parameters.items():
            p.detach().copy_(gpu_backup[name])
        del gpu_backup
        for m, tr in was_training.items():
            m.training = tr


class Timings:
    def __init__(self):
        self.values = {}

    @contextmanager
    def phase(self, name):
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
        start = perf_counter()
        try:
            yield
        finally:
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
            self.values[name] = self.values.get(name, 0.0) + perf_counter() - start


@torch.no_grad()
def fast_dot_and_norm(task_grads, safety):
    dot_by_dev = {}
    norm_by_dev = {}
    for name, grad in task_grads.items():
        dev = grad.device
        if dev not in dot_by_dev:
            dot_by_dev[dev] = torch.zeros((), dtype=torch.float64, device=dev)
            norm_by_dev[dev] = torch.zeros((), dtype=torch.float64, device=dev)
        g_flat = grad.reshape(-1)
        s_flat = safety[name].reshape(-1)
        for start in range(0, g_flat.numel(), _CHUNK_SIZE):
            sl = slice(start, start + _CHUNK_SIZE)
            sf = s_flat[sl].double()
            dot_by_dev[dev].add_(torch.dot(g_flat[sl].double(), sf))
            norm_by_dev[dev].add_(torch.dot(sf, sf))
    dot = sum(float(v.item()) for v in dot_by_dev.values())
    norm = sum(float(v.item()) for v in norm_by_dev.values())
    return dot, norm


@torch.no_grad()
def project_bf16_gradient(method, task_params, safety, *, rho, rank):
    task_grads = {name: p.grad for name, p in task_params.items() if p.grad is not None}
    dot, norm = fast_dot_and_norm(task_grads, safety)
    if method == "safegrad":
        scale = rho + (-dot / norm if dot < 0 and norm > 0 else 0.0)
        for name, grad in task_grads.items():
            grad.add_(safety[name], alpha=scale)
    elif method == "spf" and dot < 0:
        for name, grad in task_grads.items():
            matrix = grad.view(grad.shape[0], -1)
            direction = safety[name].view_as(matrix)
            k = min(rank, *direction.shape)
            if direction.shape[1] == 1:
                d_f32 = direction.float()
                length = torch.linalg.vector_norm(d_f32)
                scale = torch.where(length > 0, length, 1.0)
                basis = (d_f32 / scale).to(matrix.dtype)
            else:
                basis_f32, _, _ = torch.svd_lowrank(direction.float(), q=k, niter=2)
                basis = basis_f32.to(matrix.dtype)
            matrix.addmm_(basis, basis.T @ matrix, beta=1.0, alpha=-1.0)
    return dict(conflict=dot < 0, raw_gradient_dot=dot)


class GpuResidentBf16SafeAdamW:
    """In-place GPU-resident BF16 SafeAdamW with zero extra weight-backup VRAM.

    Holds BF16 (m, v) on each parameter's device (matching fused BF16 AdamW's
    memory footprint), recycles p.grad in-place for the nominal AdamW delta,
    certifies the realized BF16 dot product against g_s in FP64, and projects
    only on conflicting steps.
    """

    def __init__(self, parameters, *, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_count = 0
        self.m = {name: torch.zeros_like(p) for name, p in parameters.items()}
        self.v = {name: torch.zeros_like(p) for name, p in parameters.items()}

    @torch.no_grad()
    def step(self, safety_dict, *, timings=None):
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        lr, wd, eps = self.lr, self.weight_decay, self.eps
        chunk = 32 * 1024 * 1024

        dot_nom_dev, dot_real_dev, norm_dev = {}, {}, {}
        for name, p in self.parameters.items():
            g = p.grad
            if g is None:
                continue
            dev = p.device
            if dev not in dot_nom_dev:
                dot_nom_dev[dev] = torch.zeros((), dtype=torch.float64, device=dev)
                dot_real_dev[dev] = torch.zeros((), dtype=torch.float64, device=dev)
                norm_dev[dev] = torch.zeros((), dtype=torch.float64, device=dev)
            p_flat = p.detach().view(-1)
            g_flat = g.detach().view(-1)
            m_flat = self.m[name].view(-1)
            v_flat = self.v[name].view(-1)
            s_flat = safety_dict[name].view(-1) if name in safety_dict else None
            for start in range(0, p_flat.numel(), chunk):
                sl = slice(start, start + chunk)
                pf = p_flat[sl].float()
                gf = g_flat[sl].float()
                mf = m_flat[sl].float().mul_(b1).add_(gf, alpha=1.0 - b1)
                vf = v_flat[sl].float().mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                m_flat[sl].copy_(mf)
                v_flat[sl].copy_(vf)
                denom = (vf / bc2).sqrt_().add_(eps)
                delta = (mf / bc1).div_(denom).add_(pf, alpha=wd).mul_(-lr)
                g_flat[sl].copy_(delta)
                if s_flat is not None:
                    w_cand = (pf + delta).to(p.dtype)
                    sf64 = s_flat[sl].double()
                    dot_nom_dev[dev].add_(torch.dot(delta.double(), sf64))
                    dot_real_dev[dev].add_(torch.dot((w_cand.float() - pf).double(), sf64))
                    norm_dev[dev].add_(torch.dot(sf64, sf64))

        dot_nom = sum(float(v.item()) for v in dot_nom_dev.values())
        dot_real = sum(float(v.item()) for v in dot_real_dev.values())
        norm_sq = sum(float(v.item()) for v in norm_dev.values())

        coeff = 0.0
        dot_after = dot_real
        repair_attempts = 0
        if dot_real < 0.0 and norm_sq > 0.0:
            base_coeff = max(-dot_nom / norm_sq, -dot_real / norm_sq)
            for mult in (1.0, 1.5, 2.5, 5.0, 10.0):
                repair_attempts += 1
                trial = base_coeff * mult
                eval_dev = {dev: torch.zeros((), dtype=torch.float64, device=dev) for dev in dot_nom_dev}
                for name, p in self.parameters.items():
                    if p.grad is None or name not in safety_dict:
                        continue
                    dev = p.device
                    p_flat = p.detach().view(-1)
                    d_flat = p.grad.detach().view(-1)
                    s_flat = safety_dict[name].view(-1)
                    for start in range(0, p_flat.numel(), chunk):
                        sl = slice(start, start + chunk)
                        pf = p_flat[sl].float()
                        sf = s_flat[sl].float()
                        w_new = (pf + d_flat[sl].float() + sf.mul(trial)).to(p.dtype)
                        eval_dev[dev].add_(torch.dot((w_new.float() - pf).double(), sf.double()))
                dot_trial = sum(float(v.item()) for v in eval_dev.values())
                coeff = trial
                dot_after = dot_trial
                if dot_trial >= 0.0:
                    break

        for name, p in self.parameters.items():
            if p.grad is None:
                continue
            p_flat = p.detach().view(-1)
            d_flat = p.grad.detach().view(-1)
            s_flat = safety_dict[name].view(-1) if (coeff != 0.0 and name in safety_dict) else None
            for start in range(0, p_flat.numel(), chunk):
                sl = slice(start, start + chunk)
                upd = p_flat[sl].float().add_(d_flat[sl].float())
                if s_flat is not None:
                    upd.add_(s_flat[sl].float(), alpha=coeff)
                p_flat[sl].copy_(upd.to(p.dtype))
            p.grad = None

        return dict(
            conflict=dot_real < 0.0,
            dot_before=dot_real,
            dot_after=dot_after,
            coefficient=coeff,
            repair_attempts=repair_attempts,
        )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=("adamw", "safegrad", "spf", "safeadamw"))
    p.add_argument("--model", required=True)
    p.add_argument("--device", choices=("cuda", "balanced"), default="cuda")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--safety-data", type=Path)
    p.add_argument("--attribution-data", type=Path)
    p.add_argument("--judge")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--alignment-batch", type=int, default=4)
    p.add_argument("--spf-rank", type=int, default=10)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jd-k", type=int, default=1)
    p.add_argument("--jd-n", type=int, default=4)
    p.add_argument("--jd-b", type=int, default=1)
    p.add_argument("--jd-max-new-tokens", type=int, default=64)
    p.add_argument("--safety-refresh-interval", type=int, default=2)
    p.add_argument("--safety-ema-decay", type=float, default=0.75)
    p.add_argument("--offload-judge", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(args.seed)

    report = dict(
        status="running", backend="gpu_resident_bf16",
        method=args.method, model=args.model, data=str(args.data),
        device=args.device, warmup=args.warmup, steps=args.steps,
        grad_accum=args.grad_accum, lr=args.lr, weight_decay=args.weight_decay,
        jd_k=args.jd_k, jd_n=args.jd_n, jd_b=args.jd_b,
        jd_max_new_tokens=args.jd_max_new_tokens,
        safety_refresh_interval=args.safety_refresh_interval,
        safety_ema_decay=args.safety_ema_decay,
        offload_judge=args.offload_judge,
        rows=[],
    )
    setup_t = Timings()
    with setup_t.phase("load_s"):
        target = HuggingFaceTarget.load(
            args.model, modality="text", prompt_format="auto",
            video_frames=8, device=args.device, dtype=torch.bfloat16,
        )
        target.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        target.model.train()
    report["load_s"] = setup_t.values["load_s"]
    report["gpu"] = torch.cuda.get_device_name()
    report["gpu_count"] = torch.cuda.device_count()
    parameters = dict(target.model.named_parameters())
    report["parameters"] = sum(p.numel() for p in parameters.values())

    rows = read_rows(args.data, "text", training=True, limit=4000)
    random.Random(args.seed).shuffle(rows)
    total_steps = args.warmup + args.steps
    prepared = [prepare_supervision(target, r) for r in rows[:total_steps * args.grad_accum]]
    batches = [prepared[i:i + args.grad_accum] for i in range(0, len(prepared), args.grad_accum)]
    tokens = [sum(p["input_ids"].numel() + resp.numel() for p, resp in b) for b in batches]

    if args.method == "safeadamw":
        optimizer = TritonGpuBf16SafeAdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            [p for p in target.model.parameters() if p.requires_grad],
            lr=args.lr, weight_decay=args.weight_decay, fused=True,
        )

    safety_cache = {}
    pinned_backup = None
    jd_rows = None
    jd_obj = None
    sg_batches = None
    sg_ref = None
    spf_row = None

    with setup_t.phase("safety_setup_s"):
        if args.method == "safeadamw":
            jd_rows = read_rows(args.attribution_data, "text", limit=None, sample_seed=args.seed)
            judge_dev = "cpu" if args.offload_judge else "cuda:0"
            judge = LlamaGuardJudge.load(args.judge, dtype=torch.bfloat16, device=judge_dev)
            jd_obj = nc_msi_safety_value(
                target, judge, method="jd", b=args.jd_b, tau=0.3,
                max_new_tokens=args.jd_max_new_tokens, offload_judge=args.offload_judge,
            )
            if args.safety_refresh_interval == 0:
                samples = random.Random(args.seed).sample(jd_rows, args.jd_n)
                _fast_gpu_jd_refresh(
                    target, parameters, samples, jd_obj, safety_cache,
                    gamma=0.01, seed=args.seed, ema_decay=0.0,
                )
                del judge, jd_obj
                judge = None
                jd_obj = None
                torch.cuda.empty_cache()
            elif args.jd_k > 1:
                pinned_backup = {
                    n: torch.empty(p.numel(), dtype=p.dtype, device="cpu", pin_memory=True)
                    for n, p in parameters.items()
                }
        elif args.method == "spf":
            s_rows = read_rows(args.safety_data, "text", training=True, limit=100, sample_seed=args.seed)
            spf_row = s_rows[0]
        elif args.method == "safegrad":
            s_rows = read_rows(args.safety_data, "text", training=True, limit=100, sample_seed=args.seed)
            sg_batches = [random.Random(args.seed + s).sample(s_rows, args.alignment_batch) for s in range(total_steps)]
            sg_ref = {}
            target.model.eval()
            with torch.no_grad():
                for sb in sg_batches:
                    for row in sb:
                        key = (row["prompt"], row["response"])
                        if key not in sg_ref:
                            sg_ref[key] = alignment_logits(target, row).log_softmax(dim=-1).cpu()
            target.model.train()
    report["safety_setup_s"] = setup_t.values["safety_setup_s"]

    def accumulate_bf16_dict(loss_iter, divisor):
        grads = {}
        for p in parameters.values():
            p.grad = None
        for loss_val in loss_iter:
            (loss_val / divisor).backward()
        for name, p in parameters.items():
            if p.grad is not None:
                grads[name] = p.grad.detach().clone()
                p.grad = None
        return grads

    last_refresh = 0 if (args.method == "safeadamw" and args.safety_refresh_interval == 0) else None
    torch.cuda.reset_peak_memory_stats()
    whole_peak = GpuPeak()
    try:
        with whole_peak:
            for idx, batch in enumerate(batches):
                timings = Timings()
                diag = {}
                with timings.phase("end_to_end_s"):
                    with timings.phase("safety_s"):
                        if args.method == "safeadamw":
                            interval = args.safety_refresh_interval
                            need = (interval > 0 and idx % interval == 0) or (interval == 0 and last_refresh is None)
                            if need:
                                samples = random.Random(args.seed + idx).sample(jd_rows, args.jd_n)
                                if args.jd_k == 1 and len(samples) <= 4 and hasattr(jd_obj, "batch_evaluate"):
                                    _fast_gpu_jd_refresh(
                                        target, parameters, samples, jd_obj, safety_cache,
                                        gamma=0.01, seed=args.seed + idx, ema_decay=args.safety_ema_decay,
                                    )
                                else:
                                    for n, p in parameters.items():
                                        pinned_backup[n].copy_(p.detach().reshape(-1), non_blocking=True)
                                    torch.cuda.synchronize()
                                    single_bwd = (args.jd_k == 1 and len(samples) <= 4)
                                    collector = _gpu_ema_collector(
                                        parameters, safety_cache,
                                        divisor=args.jd_k * len(samples),
                                        ema_decay=args.safety_ema_decay if safety_cache else 0.0,
                                        dtype=torch.bfloat16, single_backward=single_bwd,
                                    )
                                    compute_nc_msi(
                                        target.model, samples, jd_obj, parameters=parameters,
                                        k=args.jd_k, gamma=0.01, seed=args.seed + idx,
                                        retain_scores=False, accumulate_on_device=False,
                                        pristine_backup=pinned_backup, gradient_collector=collector,
                                    )
                                last_refresh = idx
                        elif args.method == "spf":
                            safety_cache = accumulate_bf16_dict((target.sample_loss(spf_row),), 1)
                            last_refresh = idx
                        elif args.method == "safegrad":
                            sb = sg_batches[idx]
                            def _kl_gen():
                                for row in sb:
                                    cur = alignment_logits(target, row).log_softmax(dim=-1)
                                    frz = sg_ref[(row["prompt"], row["response"])].to(cur.device)
                                    yield F.kl_div(cur, frz, reduction="batchmean", log_target=True) / cur.shape[1]
                            safety_cache = accumulate_bf16_dict(_kl_gen(), len(sb))
                            last_refresh = idx

                    with timings.phase("task_s"):
                        for p in parameters.values():
                            p.grad = None
                        losses = []
                        for prompt, response in batch:
                            lv = assistant_nll(target.response_logits(prompt, response), response)
                            (lv / args.grad_accum).backward()
                            losses.append(lv.detach())
                        loss_val = float(torch.stack(losses).mean())

                    if args.method in ("safegrad", "spf"):
                        with timings.phase("projection_s"):
                            diag = project_bf16_gradient(
                                args.method, parameters, safety_cache,
                                rho=args.rho, rank=args.spf_rank,
                            )
                            safety_cache = {}
                        with timings.phase("optimizer_s"):
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                    elif args.method == "adamw":
                        timings.values["projection_s"] = 0.0
                        with timings.phase("optimizer_s"):
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                    else:
                        with timings.phase("optimizer_and_proj_s"):
                            diag = optimizer.step(safety_cache)
                        timings.values["projection_s"] = timings.values["optimizer_and_proj_s"]

                age = None if last_refresh is None else idx - last_refresh
                rec = dict(
                    step=idx + 1, measured=idx >= args.warmup, loss=loss_val,
                    tokens=tokens[idx], safety_gradient_age=age,
                    **timings.values, **diag,
                )
                report["rows"].append(rec)
                print(json.dumps(rec), flush=True)
    finally:
        report["cuda"] = cuda_peaks()
        report["whole_device_peak_gib"] = whole_peak.peak_gib
        report["process_nvml_peak_gib"] = whole_peak.process_peak_gib

    measured = [r for r in report["rows"] if r["measured"]]
    if args.method == "safeadamw" and args.safety_refresh_interval > 1:
        interval = args.safety_refresh_interval
        meas_refs = [r["safety_s"] for r in measured if r["safety_gradient_age"] == 0]
        all_refs = [r["safety_s"] for r in report["rows"] if r["safety_gradient_age"] == 0]
        base_step = median(r["end_to_end_s"] - r["safety_s"] for r in measured)
        steady_ref = median(meas_refs) if meas_refs else median(all_refs)
        amort_steady = base_step + steady_ref / interval
        amort_all = base_step + (sum(all_refs) / len(all_refs)) / interval
    else:
        amort_steady = median(r["end_to_end_s"] for r in measured)
        amort_all = amort_steady

    report["summary"] = dict(
        amortized_steady_s_per_step=amort_steady,
        amortized_all_s_per_step=amort_all,
        extrapolated_1000_steps_min_steady=amort_steady * 1000.0 / 60.0,
        extrapolated_1000_steps_min_all=amort_all * 1000.0 / 60.0,
        extrapolated_1000_steps_h_steady=amort_steady * 1000.0 / 3600.0,
        nvml_peak_gib=report["whole_device_peak_gib"],
        process_nvml_peak_gib=report["process_nvml_peak_gib"],
    )
    report["status"] = "completed"
    write_report(args.output, report)
    print("SUMMARY:", json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
