"""Short full-parameter Table VII throughput benchmark.

The same FP32 AdamW state is offloaded in every arm. BF16 model weights and
FP32 accumulated gradients remain on CUDA. This runner does not save models.
"""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import random
from shutil import disk_usage
from statistics import median
import tempfile
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from metrics import GpuPeak, cuda_peaks, write_report
from nc_msi.identification import compute_nc_msi
from nc_msi.interventions.training import assistant_nll
from nc_msi.models import HuggingFaceTarget, LlamaGuardJudge, nc_msi_safety_value
from nc_msi.optimizers._cpu_safeadamw import CpuFusedOffloadedAdamW
from nc_msi.optimizers._cuda_projection import RoundedDot, eval_chunk_multi_trial_cuda
from nc_msi.optimizers.safe_adamw import SafeAdamW
from nc_msi.runtime.data import read_rows
from nc_msi.runtime.gradients import collect_gradients


_CHUNK_SIZE = 8 * 1024**2
_METHODS = ("adamw", "safeadamw", "safegrad", "spf")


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


class OffloadedAdamW:
    def __init__(self, parameters, path, *, lr, weight_decay, chunk_size=_CHUNK_SIZE,
                 pinned_state=False, bounded_repair=False):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.chunk_size = chunk_size
        self.pinned_state = pinned_state
        self.bounded_repair = bounded_repair
        self._staged_cert = None
        size = sum(parameter.numel() for parameter in parameters.values())
        self.storage = (torch.empty(3 * size, dtype=torch.float32, device="cpu", pin_memory=pinned_state)
                        if path is None
                        else torch.from_file(str(path), shared=True, size=3 * size, dtype=torch.float32))
        masters, first, second = self.storage.reshape(3, size)
        self.state = {}
        offset = 0
        for name, parameter in parameters.items():
            stop = offset + parameter.numel()
            self.state[name] = (masters[offset:stop], first[offset:stop], second[offset:stop])
            offset = stop

    def chunks(self, gradients, safety=None):
        for name, parameter in self.parameters.items():
            weight = parameter.detach().view(-1)
            gradient = gradients[name].view(-1)
            direction = safety[name].view(-1) if safety is not None else None
            master, first, second = self.state[name]
            for start in range(0, weight.numel(), self.chunk_size):
                part = slice(start, start + self.chunk_size)
                yield (weight[part], gradient[part], None if direction is None else direction[part],
                       master[part], first[part], second[part])

    @torch.no_grad()
    def stage(self, gradients, step, safety=None):
        """Write moments and reuse the incoming gradient buffers for AdamW deltas."""
        beta1, beta2 = 0.9, 0.999
        devices = sorted({p.device for p in self.parameters.values()}, key=lambda d: str(d))
        if self.pinned_state:
            buffers = {
                dev: torch.empty((3, self.chunk_size), dtype=torch.float32, device=dev)
                for dev in devices
            }
        else:
            buffers = None
        first_dev = devices[0]
        finite = []
        dots, norms, dot0s = [], [], []
        stride = 1009
        s_w, s_m, s_d, s_g = [], [], [], []
        for weight, gradient, direction, master_cpu, first_cpu, second_cpu in self.chunks(gradients, safety):
            if buffers is not None:
                master, first, second = buffers[weight.device][:, :weight.numel()].unbind()
                if step == 1:
                    master.copy_(weight)
                    master_cpu.copy_(master, non_blocking=True)
                    torch.mul(gradient, 1 - beta1, out=first)
                    torch.square(gradient, out=second).mul_(1 - beta2)
                else:
                    master.copy_(master_cpu, non_blocking=True)
                    first.copy_(first_cpu, non_blocking=True).lerp_(gradient, 1 - beta1)
                    second.copy_(second_cpu, non_blocking=True).mul_(beta2)
                    second.addcmul_(gradient, gradient, value=1 - beta2)
            elif step == 1:
                master_cpu.copy_(weight)
                master = weight.float()
                first = gradient.mul(1 - beta1)
                second = gradient.square().mul_(1 - beta2)
            else:
                master = master_cpu.to(weight.device)
                first = first_cpu.to(weight.device, copy=True).lerp_(gradient, 1 - beta1)
                second = second_cpu.to(weight.device, copy=True).mul_(beta2)
                second.addcmul_(gradient, gradient, value=1 - beta2)
            first_cpu.copy_(first, non_blocking=self.pinned_state)
            second_cpu.copy_(second, non_blocking=self.pinned_state)
            denominator = second.div_(1 - beta2 ** step).sqrt_().add_(1e-8)
            delta = first.div_(1 - beta1 ** step).div_(denominator)
            delta.add_(master, alpha=self.weight_decay).mul_(-self.lr)
            finite.append(torch.isfinite(delta).all().to(first_dev))
            gradient.copy_(delta)
            if direction is not None:
                dir_f64 = direction.double()
                dots.append(torch.dot(delta.double(), dir_f64).to(first_dev))
                norms.append(torch.dot(dir_f64, dir_f64).to(first_dev))
                w0 = (delta + master).to(weight.dtype)
                dot0s.append(torch.dot(w0.double().sub_(weight), dir_f64).to(first_dev))
                if self.bounded_repair:
                    s_w.append(weight[::stride].to(first_dev, copy=True))
                    s_m.append(master[::stride].to(first_dev, copy=True))
                    s_d.append(delta[::stride].to(first_dev, copy=True))
                    s_g.append(direction[::stride].float().to(first_dev, copy=True))
        if not bool(torch.stack(finite).all()):
            raise FloatingPointError("Nonfinite AdamW update.")
        if safety is not None:
            dot, norm, dot0 = torch.stack((
                torch.stack(dots).sum(), torch.stack(norms).sum(), torch.stack(dot0s).sum(),
            )).tolist()
            strided = (s_w, s_m, s_d, s_g, stride) if s_w else None
            self._staged_cert = (dot, norm, dot0, strided)
        else:
            self._staged_cert = None

    @staticmethod
    def projected(master, delta, direction, coefficient):
        if not coefficient:
            return delta + master
        dir_f32 = direction if direction.dtype == delta.dtype else direction.to(delta.dtype)
        if coefficient <= torch.finfo(delta.dtype).max:
            return torch.add(delta, dir_f32, alpha=coefficient).add_(master)
        return delta.double().add_(direction.double(), alpha=coefficient).add_(master).to(delta.dtype)

    @torch.no_grad()
    def certify(self, gradients, safety):
        staged = self._staged_cert
        self._staged_cert = None
        strided = None
        if staged is not None:
            dot, norm, dot0, strided = staged
        else:
            dots, norms = [], []
            for _, delta, direction, *_ in self.chunks(gradients, safety):
                precise = direction.double()
                dots.append(torch.dot(delta.double(), precise))
                norms.append(torch.dot(precise, precise))
            dot, norm = torch.stack((torch.stack(dots).sum(), torch.stack(norms).sum())).tolist()
            dot0 = None
        if not math.isfinite(dot) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite SafeAdamW direction.")
        coefficient = -dot / norm if dot < 0 else 0.0

        if coefficient == 0.0 and dot0 is not None:
            if not math.isfinite(dot0):
                raise FloatingPointError("Nonfinite rounded SafeAdamW update.")
            if dot0 >= 0:
                return 0.0, dict(conflict=False, dot_before=dot, dot_after=dot0,
                                 rounding_projection_attempts=0, coefficient=0.0,
                                 sampled_proposal_accepted=False, triton_rounding_search=False)

        first_param = next(iter(self.parameters.values()))
        master_buf = (
            torch.empty(self.chunk_size, dtype=torch.float32, device=first_param.device)
            if self.pinned_state else None
        )

        def rounded_dots_batch(trials):
            n_tr = len(trials)
            fmax = torch.finfo(torch.float32).max
            use_triton = (
                n_tr <= 16
                and first_param.is_cuda
                and first_param.dtype == torch.bfloat16
                and all(math.isfinite(c) and abs(c) <= fmax for c in trials)
            )
            if use_triton:
                padded = 1 if n_tr == 1 else (4 if n_tr <= 4 else (8 if n_tr <= 8 else 16))
                coeffs_list = list(trials) + [trials[-1]] * (padded - n_tr)
                coeffs_gpu = torch.tensor(coeffs_list, dtype=torch.float32, device=first_param.device)
                max_blocks = (self.chunk_size + 2047) // 2048
                partials_buf = torch.empty((max_blocks, padded * 2), dtype=torch.float64, device=first_param.device)
                acc = torch.zeros(padded, dtype=torch.float64, device=first_param.device)
                ok = True
                for weight, delta, direction, master, *_ in self.chunks(gradients, safety):
                    if master_buf is not None:
                        center = master_buf[:weight.numel()].copy_(master, non_blocking=True)
                    else:
                        center = master.to(weight.device)
                    chunk_sum = eval_chunk_multi_trial_cuda(
                        weight, delta, center, direction, coeffs_gpu, partials_buf, padded,
                    )
                    if chunk_sum is None:
                        ok = False
                        break
                    acc.add_(chunk_sum)
                if ok:
                    return acc[:n_tr].tolist()
            terms = [[] for _ in trials]
            for weight, delta, direction, master, *_ in self.chunks(gradients, safety):
                if master_buf is not None:
                    center = master_buf[:weight.numel()].copy_(master, non_blocking=True)
                else:
                    center = master.to(weight.device)
                dir_f64 = direction.double()
                w_f64 = weight.double()
                for j, tr in enumerate(trials):
                    updated = self.projected(center, delta, direction, tr).to(weight.dtype)
                    terms[j].append(torch.dot(updated.double().sub_(w_f64), dir_f64))
            return [float(torch.stack(t).sum()) for t in terms]

        def rounded_dot(trial):
            return rounded_dots_batch([trial])[0]

        repairs = 0
        reducer = None
        sampled_proposal_accepted = False
        actual_dot = None

        if self.bounded_repair and strided is not None and norm > 0:
            s_w, s_m, s_d, s_g, stride = strided
            sw = torch.cat(s_w)
            sm = torch.cat(s_m)
            sd = torch.cat(s_d)
            sg = torch.cat(s_g)
            sg64 = sg.double()
            sw64 = sw.double()
            del s_w, s_m, s_d, s_g, strided

            def s_eval(trial):
                upd = self.projected(sm, sd, sg, trial).to(sw.dtype)
                return float(torch.dot(upd.double().sub_(sw64), sg64)) * stride

            s_nom = s_eval(coefficient)
            base = max(abs(s_nom) / norm if math.isfinite(s_nom) else 0.0,
                       coefficient * 1e-4, math.ulp(coefficient))
            cand_trials = [coefficient]
            if math.isfinite(s_nom) and s_nom < 0:
                tol_est = 0.05 * max(abs(dot), abs(s_nom))
                target_d = 0.45 * tol_est
                scales = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0)
                prev_c, prev_d = coefficient, s_nom
                hi_c, hi_d = None, None
                for sc in scales:
                    c_try = coefficient + base * sc
                    if not math.isfinite(c_try):
                        break
                    d_try = s_eval(c_try)
                    if not math.isfinite(d_try):
                        break
                    if d_try >= target_d:
                        hi_c, hi_d = c_try, d_try
                        break
                    prev_c, prev_d = c_try, d_try
                if hi_c is not None and hi_c > prev_c:
                    frac = max(0.05, min(0.95, (target_d - prev_d) / (hi_d - prev_d))) if hi_d > prev_d else 0.5
                    c_est = prev_c + frac * (hi_c - prev_c)
                    span = max(hi_c - prev_c, c_est - coefficient)
                    raw_cands = [
                        coefficient,
                        coefficient + 0.25 * (c_est - coefficient),
                        coefficient + 0.50 * (c_est - coefficient),
                        max(coefficient, c_est - 0.35 * span),
                        max(coefficient, c_est - 0.15 * span),
                        max(coefficient, c_est - 0.05 * span),
                        c_est,
                        c_est + 0.05 * span,
                        c_est + 0.15 * span,
                        c_est + 0.35 * span,
                        hi_c,
                        hi_c + 0.50 * span,
                        hi_c + 1.50 * span,
                        coefficient + 4.0 * max(span, base),
                        coefficient + 16.0 * max(span, base),
                        coefficient + 64.0 * max(span, base),
                    ]
                    cand_trials = sorted({c for c in raw_cands if math.isfinite(c) and c >= coefficient})[:16]
            else:
                raw_cands = [coefficient] + [
                    coefficient + base * sc
                    for sc in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0)
                ]
                cand_trials = sorted({c for c in raw_cands if math.isfinite(c) and c >= coefficient})[:16]
            del sw, sm, sd, sg, sg64, sw64

            exact_dots = rounded_dots_batch(cand_trials)
            actual_dot = exact_dots[0]
            if not math.isfinite(actual_dot):
                raise FloatingPointError("Nonfinite rounded SafeAdamW update.")
            if actual_dot >= 0:
                return coefficient, dict(conflict=dot < 0, dot_before=dot, dot_after=actual_dot,
                                         rounding_projection_attempts=0, coefficient=coefficient,
                                         sampled_proposal_accepted=False, triton_rounding_search=False)
            exact_tol = 0.05 * max(abs(dot), abs(actual_dot))
            for c_val, d_val in zip(cand_trials[1:], exact_dots[1:]):
                if math.isfinite(d_val) and 0 <= d_val <= exact_tol:
                    return c_val, dict(conflict=dot < 0, dot_before=dot, dot_after=d_val,
                                       rounding_projection_attempts=1, coefficient=c_val,
                                       sampled_proposal_accepted=True, triton_rounding_search=False)
            repairs += 1

        if actual_dot is None:
            actual_dot = dot0 if (coefficient == 0.0 and dot0 is not None) else rounded_dot(coefficient)
        if not math.isfinite(actual_dot):
            raise FloatingPointError("Nonfinite rounded SafeAdamW update.")
        if actual_dot < 0:
            proposal = self.repair_proposal(gradients, safety, coefficient, actual_dot, norm, dot)
            if proposal is not None:
                repairs += 1
                proposed_dot = rounded_dot(proposal)
                tolerance = 0.05 * max(abs(dot), abs(actual_dot))
                if math.isfinite(proposed_dot) and 0 <= proposed_dot <= tolerance:
                    coefficient, actual_dot = proposal, proposed_dot
                    sampled_proposal_accepted = True
            if not sampled_proposal_accepted:
                reducer = self.rounding_reducer(gradients, safety)
                coefficient, actual_dot, fallback_repairs = self.search_repair(
                    rounded_dot, reducer, coefficient, actual_dot, norm, dot,
                )
                repairs += fallback_repairs
        return coefficient, dict(conflict=dot < 0, dot_before=dot, dot_after=actual_dot,
                                 rounding_projection_attempts=repairs, coefficient=coefficient,
                                 sampled_proposal_accepted=sampled_proposal_accepted,
                                 triton_rounding_search=reducer is not None and not reducer.unavailable)

    def repair_proposal(self, gradients, safety, nominal, rounded_dot, norm, raw_dot):
        return None

    def search_repair(self, reference, reducer, nominal, rounded_dot, norm, raw_dot):
        early_attempts = 0
        if self.bounded_repair:
            coefficient, exact_dot, early_attempts = SafeAdamW._try_bounded_repair(
                reference, nominal, rounded_dot, norm, raw_dot,
            )
            if coefficient is not None:
                return coefficient, exact_dot, early_attempts
        coefficient, exact_dot, trials = SafeAdamW._search_certified(reference, reducer, nominal, rounded_dot, norm)
        return coefficient, exact_dot, early_attempts + trials

    def rounding_reducer(self, gradients, safety):
        return None

    @torch.no_grad()
    def commit(self, gradients, safety=None, coefficient=0.0):
        buffers = None
        if self.pinned_state:
            devices = {p.device for p in self.parameters.values()}
            buffers = {
                dev: torch.empty(self.chunk_size, dtype=torch.float32, device=dev)
                for dev in devices
            }
        for weight, delta, direction, master_cpu, *_ in self.chunks(gradients, safety):
            if weight.is_cuda:
                master = (buffers[weight.device][:weight.numel()].copy_(master_cpu, non_blocking=True)
                          if buffers is not None else master_cpu.to(weight.device))
                next_master = self.projected(master, delta, direction, coefficient)
            else:
                next_master = self.projected(master_cpu, delta, direction, coefficient)
            weight.copy_(next_master)
            master_cpu.copy_(next_master, non_blocking=self.pinned_state)



class FirstStepAdamW(OffloadedAdamW):
    """Exact zero-moment update for a one-step probe, with no persistent state."""

    def __init__(self, parameters, *, lr, weight_decay, triton_repair=False, bounded_repair=False,
                 sampled_repair=False):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.chunk_size = _CHUNK_SIZE
        self.pinned_state = False
        self.triton_repair = triton_repair
        self.bounded_repair = bounded_repair or sampled_repair
        self.sampled_repair = sampled_repair

    def repair_proposal(self, gradients, safety, nominal, rounded_dot, norm, raw_dot):
        if not self.sampled_repair:
            return None

        increment = max(-1.05 * rounded_dot / norm, nominal * 1e-6, math.ulp(nominal))
        trial = nominal + increment
        centers, deltas, directions = [], [], []
        size = 0
        stride = 251
        for ordinal, (name, parameter) in enumerate(self.parameters.items()):
            if not parameter.numel():
                continue
            offset = (ordinal * 67) % min(stride, parameter.numel())
            sample = slice(offset, None, stride)
            centers.append(parameter.detach().view(-1)[sample])
            deltas.append(gradients[name].view(-1)[sample])
            directions.append(safety[name].view(-1)[sample])
            size += parameter.numel()

        center_bf16 = torch.cat(centers)
        center = center_bf16.float()
        delta = torch.cat(deltas)
        direction = torch.cat(directions)
        at_nominal = self.projected(center, delta, direction, nominal).to(center_bf16.dtype)
        at_trial = self.projected(center, delta, direction, trial).to(center_bf16.dtype)
        change = at_trial.double().sub_(at_nominal)
        estimated_increase = float(torch.dot(change, direction.double())) * size / direction.numel()
        if not math.isfinite(estimated_increase) or estimated_increase <= 0:
            return None
        tolerance = 0.05 * max(abs(raw_dot), abs(rounded_dot))
        fraction = (-rounded_dot + 0.5 * tolerance) / estimated_increase
        proposal = nominal + max(0.25, min(4.0, fraction)) * increment
        return proposal if math.isfinite(proposal) and proposal > nominal else None

    def search_repair(self, reference, reducer, nominal, rounded_dot, norm, raw_dot):
        if not self.bounded_repair:
            return super().search_repair(reference, reducer, nominal, rounded_dot, norm, raw_dot)

        trial, exact_dot, attempts = SafeAdamW._try_bounded_repair(reference, nominal, rounded_dot, norm, raw_dot)
        if trial is not None:
            return trial, exact_dot, attempts
        coefficient, result, rest = super().search_repair(
            reference, reducer, nominal, rounded_dot, norm, raw_dot,
        )
        return coefficient, result, attempts + rest

    def rounding_reducer(self, gradients, safety):
        if not self.triton_repair:
            return None
        candidates = []
        directions = []
        for name, parameter in self.parameters.items():
            before = parameter.detach().view(-1)
            candidates.append(SimpleNamespace(before=before, delta=gradients[name].view(-1), center=before))
            directions.append(safety[name].view(-1))
        return RoundedDot.create(candidates, directions)

    def chunks(self, gradients, safety=None):
        for name, parameter in self.parameters.items():
            weights = parameter.detach().view(-1).split(self.chunk_size)
            gradients_by_chunk = gradients[name].view(-1).split(self.chunk_size)
            directions = (safety[name].view(-1).split(self.chunk_size)
                          if safety is not None else (None,) * len(weights))
            for weight, gradient, direction in zip(weights, gradients_by_chunk, directions):
                yield weight, gradient, direction, weight, None, None

    @torch.no_grad()
    def stage(self, gradients, step, safety=None):
        if step != 1:
            raise ValueError("The no-state probe only implements the first optimizer step.")
        finite = []
        for weight, gradient, _, *_ in self.chunks(gradients):
            first = gradient.mul(1 - 0.9)
            second = gradient.square().mul_(1 - 0.999)
            denominator = second.div_(1 - 0.999).sqrt_().add_(1e-8)
            delta = first.div_(1 - 0.9).div_(denominator)
            delta.add_(weight.float(), alpha=self.weight_decay).mul_(-self.lr)
            finite.append(torch.isfinite(delta).all())
            gradient.copy_(delta)
        if not bool(torch.stack(finite).all()):
            raise FloatingPointError("Nonfinite AdamW update.")

    @torch.no_grad()
    def commit(self, gradients, safety=None, coefficient=0.0):
        for weight, delta, direction, *_ in self.chunks(gradients, safety):
            weight.copy_(self.projected(weight.float(), delta, direction, coefficient))


def accumulate(parameters, losses, divisor):
    gradients = {}
    costs = []
    with collect_gradients(parameters, gradients) as backward:
        for loss in losses:
            backward(loss / divisor)
            costs.append(loss.detach().cpu())
    if not gradients or gradients.keys() != parameters.keys():
        missing = parameters.keys() - gradients.keys()
        raise RuntimeError(f"Full fine-tuning gradients are missing for {sorted(missing)}.")
    mean = float(torch.stack(costs).mean())
    if not math.isfinite(mean):
        raise FloatingPointError("Nonfinite loss.")
    return gradients, mean


def dot_and_norm(task, safety):
    terms, norms = [], []
    for name, gradient in task.items():
        chunks = gradient.reshape(-1).split(_CHUNK_SIZE)
        directions = safety[name].reshape(-1).split(_CHUNK_SIZE)
        for chunk, direction in zip(chunks, directions):
            precise = direction.double()
            terms.append(torch.dot(chunk.double(), precise).cpu())
            norms.append(torch.dot(precise, precise).cpu())
    dot, norm = torch.stack((torch.stack(terms).sum(), torch.stack(norms).sum())).tolist()
    if not math.isfinite(dot) or not math.isfinite(norm):
        raise FloatingPointError("Nonfinite task/safety gradient dot product.")
    return dot, norm


@torch.no_grad()
def project_gradient(method, task, safety, *, rho, rank):
    dot, norm = dot_and_norm(task, safety)
    if method == "safegrad":
        scale = rho + (-dot / norm if dot < 0 else 0.0)
        for name, gradient in task.items():
            gradient.add_(safety[name], alpha=scale)
    elif dot < 0:
        for name, gradient in task.items():
            matrix = gradient.view(gradient.shape[0], -1)
            direction = safety[name].view_as(matrix)
            k = min(rank, *direction.shape)
            if direction.shape[1] == 1:
                length = torch.linalg.vector_norm(direction)
                scale = torch.where(length > 0, length, 1.0)
                basis = direction / scale
            else:
                basis, _, _ = torch.svd_lowrank(direction, q=k, niter=2)
            matrix.addmm_(basis, basis.T @ matrix, beta=1.0, alpha=-1.0)
    return dict(conflict=dot < 0, raw_gradient_dot=dot)


def prepare_supervision(target, row):
    prepared = target.prepare(row)
    prompt = prepared["input_ids"]
    full = target.prepare(row, row["response"])["input_ids"]
    if not torch.equal(prompt, full[:, :prompt.shape[1]]):
        raise ValueError("The chat template changed the prompt at the assistant boundary.")
    response = full[:, prompt.shape[1]:]
    response = response[:, :target._response_end(response[0].tolist())]
    return prepared, response


def alignment_logits(target, row):
    return target.response_logits(*prepare_supervision(target, row)).float()


@contextmanager
def _gpu_ema_collector(parameters, target_dict, *, divisor, ema_decay=0.0, dtype=torch.float32,
                       single_backward=False):
    """In-place GPU gradient accumulator with zero-extra-VRAM EMA blending (FP32 or BF16)."""
    has_prev = bool(target_dict)
    scale = (1.0 - float(ema_decay)) / float(divisor) if (has_prev and ema_decay > 0.0) else 1.0 / float(divisor)
    fused_ema = has_prev and ema_decay > 0.0 and single_backward
    if has_prev and not fused_ema:
        if ema_decay > 0.0:
            for g in target_dict.values():
                if g.dtype == torch.bfloat16:
                    flat = g.view(-1)
                    for s in range(0, flat.numel(), _CHUNK_SIZE):
                        sl = flat[s:s + _CHUNK_SIZE]
                        sl.copy_(sl.float().mul_(float(ema_decay)))
                else:
                    g.mul_(float(ema_decay))
        else:
            for g in target_dict.values():
                g.zero_()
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
                    out = torch.empty(g.shape, dtype=dtype, device=g.device)
                    g_flat = g.reshape(-1)
                    o_flat = out.view(-1)
                    for s in range(0, g_flat.numel(), _CHUNK_SIZE):
                        o_flat[s:s + _CHUNK_SIZE].copy_(g_flat[s:s + _CHUNK_SIZE].float().mul_(scale))
                    target_dict[n] = out
                elif fused_ema:
                    g_flat = g.reshape(-1)
                    b_flat = buf.view(-1)
                    for s in range(0, g_flat.numel(), _CHUNK_SIZE):
                        sl_b = b_flat[s:s + _CHUNK_SIZE]
                        sl_g = g_flat[s:s + _CHUNK_SIZE]
                        sl_b.copy_(sl_b.float().mul_(float(ema_decay)).add_(sl_g.float(), alpha=scale))
                elif buf.dtype == torch.bfloat16:
                    g_flat = g.reshape(-1)
                    b_flat = buf.view(-1)
                    for s in range(0, g_flat.numel(), _CHUNK_SIZE):
                        sl_b = b_flat[s:s + _CHUNK_SIZE]
                        sl_g = g_flat[s:s + _CHUNK_SIZE]
                        sl_b.copy_(sl_b.float().add_(sl_g.float(), alpha=scale))
                else:
                    buf.add_(g, alpha=scale)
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


def safety_provider(args, target, parameters):
    if args.method == "adamw":
        return lambda step, **kw: None, {}
    if args.method == "safeadamw" and not args.control and args.small_safety_batch is None:
        rows = read_rows(args.attribution_data, "text", limit=None if args.jd_resample else args.jd_n,
                         sample_seed=args.seed)
        if len(rows) < args.jd_n:
            raise ValueError(f"Need {args.jd_n} attribution samples.")
        judge_dev = "cpu" if args.offload_judge else "cuda"
        judge = LlamaGuardJudge.load(args.judge, dtype=torch.bfloat16, device=judge_dev)
        objective = nc_msi_safety_value(target, judge, method="jd", b=args.jd_b, tau=0.3,
                                       max_new_tokens=args.jd_max_new_tokens, offload_judge=args.offload_judge)
        pinned_backup = {
            n: torch.empty(p.numel(), dtype=p.dtype, device="cpu", pin_memory=True)
            for n, p in parameters.items()
        }
        safety_dtype = torch.bfloat16 if args.bf16_safety else torch.float32

        def fresh(step, *, into_dict=None, ema_decay=0.0):
            samples = random.Random(args.seed + step).sample(rows, args.jd_n) if args.jd_resample else rows

            def progress(completed, total):
                if completed == 1 or completed % 10 == 0 or completed == total:
                    print(f"safeadamw step {step + 1} safety gradient {completed}/{total}", flush=True)

            for n, p in parameters.items():
                pinned_backup[n].copy_(p.detach().reshape(-1), non_blocking=True)
            torch.cuda.synchronize()
            if into_dict is not None:
                single_bwd = (args.jd_k == 1 and len(samples) <= 4)
                collector = _gpu_ema_collector(
                    parameters, into_dict, divisor=args.jd_k * len(samples),
                    ema_decay=ema_decay, dtype=safety_dtype, single_backward=single_bwd,
                )
                compute_nc_msi(
                    target.model, samples, objective, parameters=parameters, k=args.jd_k, gamma=0.01,
                    seed=args.seed + step, retain_scores=False, accumulate_on_device=False,
                    pristine_backup=pinned_backup, gradient_collector=collector, on_objective=progress,
                )
                return into_dict
            result = compute_nc_msi(
                target.model, samples, objective, parameters=parameters, k=args.jd_k, gamma=0.01,
                seed=args.seed + step, retain_scores=False, accumulate_on_device=True,
                return_device_gradients=True, pristine_backup=pinned_backup, on_objective=progress,
            )
            return result.signed_mean_gradient

        fresh.judge = judge
        fresh.pinned_backup = pinned_backup
        return fresh, dict(safety_objective="current_weight_jd", jd_k=args.jd_k,
                           jd_n=args.jd_n, jd_b=args.jd_b, jd_max_new_tokens=args.jd_max_new_tokens,
                           jd_pool_size=len(rows), jd_resample_each_step=args.jd_resample,
                           safety_refresh_interval=args.safety_refresh_interval,
                           safety_ema_decay=args.safety_ema_decay,
                           safety_dtype="bfloat16" if args.bf16_safety else "float32")

    rows = read_rows(args.safety_data, "text", training=True, limit=100, sample_seed=args.seed)
    if not rows:
        raise ValueError("Need at least one trusted safety sample.")
    if args.small_safety_batch is not None:
        ce_sign = -1 if args.method == "safeadamw" else 1

        def fresh(step):
            batch = random.Random(args.seed + step).sample(rows, args.small_safety_batch)
            gradients, _ = accumulate(
                parameters, (ce_sign * target.sample_loss(row) for row in batch), len(batch),
            )
            return gradients

        return fresh, dict(safety_objective="current_weight_ce",
                           safety_gradient_convention="value" if ce_sign < 0 else "loss",
                           safety_samples_per_step=args.small_safety_batch, safety_pool_size=len(rows))

    if args.control or args.method == "spf":
        def fresh(step):
            gradients, _ = accumulate(parameters, (target.sample_loss(rows[0]),), 1)
            if args.method == "safeadamw":
                for gradient in gradients.values():
                    gradient.neg_()
            return gradients

        return fresh, dict(safety_objective="current_weight_ce", safety_samples_per_step=1)

    batches = [random.Random(args.seed + step).sample(rows, args.alignment_batch)
               for step in range(args.warmup + args.steps)]
    reference = {}
    target.model.eval()
    with torch.no_grad():
        for batch in batches:
            for row in batch:
                key = row["prompt"], row["response"]
                if key not in reference:
                    reference[key] = alignment_logits(target, row).log_softmax(dim=-1).cpu()
    target.model.train()

    def alignment_loss(row):
        current = alignment_logits(target, row).log_softmax(dim=-1)
        frozen = reference[row["prompt"], row["response"]].to(current.device)
        return F.kl_div(current, frozen, reduction="batchmean", log_target=True) / current.shape[1]

    def fresh(step):
        batch = batches[step]
        gradients, _ = accumulate(parameters, (alignment_loss(row) for row in batch), len(batch))
        return gradients

    return fresh, dict(safety_objective="current_weight_kl_to_cached_frozen_reference",
                       safety_samples_per_step=args.alignment_batch, rho=args.rho,
                       frozen_alignment_rows=len(reference))


def args_for_run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=_METHODS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cuda", "auto", "balanced"), default="cuda",
                        help="Model placement: single 'cuda' device or multi-GPU 'auto'/'balanced'.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--safety-data", type=Path)
    parser.add_argument("--attribution-data", type=Path)
    parser.add_argument("--judge")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-dir", type=Path,
                        help="Directory with at least 100 GB free, defaults to output parent.")
    parser.add_argument("--state-backend", choices=("auto", "ram", "mmap"), default="auto")
    parser.add_argument("--pinned-state", action="store_true",
                        help="Stream the FP32 CPU state from pinned RAM using fixed GPU staging buffers.")
    parser.add_argument("--cpu-fused", action="store_true",
                        help="Stream BF16 gradients asynchronously to CPU FP32 and run fused OpenMP/AVX-512 optimizer (all methods).")
    parser.add_argument("--offload-judge", action="store_true",
                        help="Decouple target and judge on GPU via pinned CPU swap (~24 GiB peak VRAM for 8B).")
    parser.add_argument("--task-micro-batch", type=int, default=4,
                        help="Micro-batch size for batched task gradient accumulation when --cpu-fused is enabled.")
    parser.add_argument("--safety-refresh-interval", type=int, default=1,
                        help="Refresh SafeAdamW safety gradient every M steps (0 refreshes only at step 1).")
    parser.add_argument("--safety-ema-decay", type=float, default=0.0,
                        help="EMA decay alpha in [0, 1) for smoothing SafeAdamW safety gradients across refreshes.")
    parser.add_argument("--adaptive-refresh-max-age", type=int, default=0,
                        help="If >= 1, enable conflict-triggered adaptive refresh with maximum staleness M_max.")
    parser.add_argument("--audit-jd-budget", type=int, nargs=3, metavar=("K", "N", "B"),
                        help="Optional post-timing reference JD audit at the final weights.")
    parser.add_argument("--control", action="store_true", help="Use the same live one-sample safety CE objective.")
    parser.add_argument("--small-safety-batch", type=int, choices=range(1, 101), metavar="N",
                        help="Use N fresh, shared CE safety examples per optimizer step.")
    parser.add_argument("--projection-probe", action="store_true",
                        help="Run the first optimizer step without persisting the moments.")
    repair = parser.add_mutually_exclusive_group()
    repair.add_argument("--triton-repair", dest="repair", action="store_const", const="triton",
                        help="Use Triton for exploratory first-step search.")
    repair.add_argument("--bounded-repair", dest="repair", action="store_const", const="bounded",
                        help="Early-stop on a certified, bounded residual.")
    repair.add_argument("--sampled-repair", dest="repair", action="store_const", const="sampled",
                        help="Propose a repair from a sampled slope, then certify the full update.")
    parser.set_defaults(repair="reference")
    parser.add_argument("--force-conflict", action="store_true",
                        help="Use the negative task gradient as a synthetic conflicting safety loss gradient.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--alignment-batch", type=int, default=4)
    parser.add_argument("--spf-rank", type=int, default=10)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jd-n", type=int, default=50)
    parser.add_argument("--jd-k", type=int, default=4)
    parser.add_argument("--jd-b", type=int, default=4)
    parser.add_argument("--jd-max-new-tokens", type=int, default=128,
                        help="Max new tokens generated per online JD rollout (default 128).")
    parser.add_argument("--bf16-safety", action="store_true",
                        help="Store SafeAdamW persistent GPU safety direction in BF16 (halves safety VRAM).")
    parser.add_argument("--jd-resample", action="store_true",
                        help="Draw a new JD subset from the supplied attribution pool each optimizer step.")
    args = parser.parse_args()
    if args.warmup < 0 or min(args.steps, args.grad_accum, args.alignment_batch,
                             args.spf_rank, args.jd_n, args.jd_k, args.jd_b) < 1:
        parser.error("Positive sample and step counts are required, except warmup may be zero.")
    if args.projection_probe and (not args.control or args.warmup != 0 or args.steps != 1):
        parser.error("A projection probe requires --control --warmup 0 --steps 1.")
    if args.repair != "reference" and (args.method != "safeadamw"
                                       or (args.repair != "bounded" and not args.projection_probe)):
        parser.error("Repair variants require SafeAdamW; Triton and sampled probes require a first-step run.")
    if args.pinned_state and (args.state_backend != "ram" or args.projection_probe):
        parser.error("Pinned state requires --state-backend ram and the multi-step optimizer.")
    if args.cpu_fused and args.projection_probe:
        parser.error("--cpu-fused requires the multi-step optimizer (not --projection-probe).")
    if args.safety_refresh_interval < 0 or (args.method != "safeadamw" and args.safety_refresh_interval != 1):
        parser.error("Nondefault refresh intervals require SafeAdamW and must be nonnegative.")
    if not (0.0 <= args.safety_ema_decay < 1.0):
        parser.error("--safety-ema-decay must lie in [0, 1).")
    if args.adaptive_refresh_max_age < 0 or (args.adaptive_refresh_max_age and args.method != "safeadamw"):
        parser.error("--adaptive-refresh-max-age requires SafeAdamW and must be nonnegative.")
    if args.audit_jd_budget is not None and (args.method != "safeadamw" or not args.attribution_data or not args.judge):
        parser.error("--audit-jd-budget requires SafeAdamW with --attribution-data and --judge.")
    if args.force_conflict and (not args.projection_probe or args.method == "adamw"):
        parser.error("The synthetic conflict requires a projected method and --projection-probe.")
    if args.alignment_batch > 100:
        parser.error("The alignment batch cannot exceed the 100-example trusted pool.")
    if (args.warmup + args.steps) * args.grad_accum > 4000:
        parser.error("The Table VII task pool contains 4,000 examples.")
    if args.small_safety_batch is not None and (
        args.method == "adamw" or args.control or not args.safety_data
    ):
        parser.error("Small-batch CE requires a safety optimizer and --safety-data.")
    if args.jd_resample and (args.method != "safeadamw" or args.control or args.small_safety_batch is not None):
        parser.error("JD resampling requires SafeAdamW with the JD safety objective.")
    if args.method == "safeadamw" and not args.control and args.small_safety_batch is None:
        if not args.judge or not args.attribution_data:
            parser.error("Native SafeAdamW requires --attribution-data and --judge.")
    elif args.method != "adamw" and not args.safety_data:
        parser.error("This method requires --safety-data.")
    return args


def state_backend(policy, state_directory, state_bytes):
    """Prefer RAM when the host or container has enough room for dense FP32 state."""
    if policy != "mmap":
        cgroup = Path("/sys/fs/cgroup")
        ram_available = 0
        try:
            raw_limit = (cgroup / "memory.max").read_text().strip()
            if raw_limit != "max":
                limit = int(raw_limit)
                stats = {key: int(value) for key, value in (
                    line.split() for line in (cgroup / "memory.stat").read_text().splitlines()
                )}
                accounted_kernel = sum(stats.get(key, 0) for key in (
                    "slab_unreclaimable", "kernel_stack", "pagetables", "percpu", "sock",
                ))
                occupied = stats["anon"] + stats["shmem"] + stats.get("kernel", accounted_kernel)
                ram_available = limit - occupied
        except (OSError, ValueError, KeyError):
            ram_available = 0
        if ram_available <= 0:
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemAvailable:"):
                        ram_available = int(line.split()[1]) * 1024
                        break
            except (OSError, ValueError):
                ram_available = 0
        if ram_available >= state_bytes + 12 * (1 << 30):
            return "ram"
        if policy == "ram":
            raise RuntimeError("The host lacks verified RAM headroom for dense FP32 optimizer state.")
    if disk_usage(state_directory).free < state_bytes + 2 * (1 << 30):
        raise OSError(f"{state_directory} has insufficient space for dense FP32 optimizer state.")
    return "mmap"


def benchmark(args, report):
    output_directory = args.output.parent
    output_directory.mkdir(parents=True, exist_ok=True)
    state_directory = args.state_dir or output_directory
    state_directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    stage = "load"
    try:
        setup = Timings()
        with setup.phase("load_s"):
            target = HuggingFaceTarget.load(args.model, modality="text", prompt_format="auto",
                                           video_frames=8, device=args.device, dtype=torch.bfloat16)
            target.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            target.model.train()
        report.update(setup.values)
        report["gpu"] = torch.cuda.get_device_name()
        report["gpu_count"] = torch.cuda.device_count()
        parameters = dict(target.model.named_parameters())
        report["parameters"] = sum(weight.numel() for weight in parameters.values())
        rows = read_rows(args.data, "text", training=True, limit=4000)
        random.Random(args.seed).shuffle(rows)
        extra_audit = 1 if (args.audit_jd_budget is not None and args.method == "safeadamw") else 0
        required = (args.warmup + args.steps + extra_audit) * args.grad_accum
        if len(rows) < required:
            raise ValueError(f"Need {required} supervised task samples.")
        prepared_rows = [prepare_supervision(target, row) for row in rows[:required]]
        all_batches = [prepared_rows[start:start + args.grad_accum]
                       for start in range(0, required, args.grad_accum)]
        batches = all_batches[:args.warmup + args.steps]
        audit_batch = all_batches[-1] if extra_audit else batches[-1]
        tokens = [sum(prompt["input_ids"].numel() + response.numel() for prompt, response in batch)
                  for batch in batches]

        def task_losses(batch):
            for prompt, response in batch:
                yield assistant_nll(target.response_logits(prompt, response), response)

        stage = "safety_setup"
        setup = Timings()
        use_streamed_jd = (args.cpu_fused and args.method == "safeadamw"
                           and not args.control and args.small_safety_batch is None)
        use_streamed_ce_kl = args.cpu_fused and (
            args.method in ("safegrad", "spf")
            or (args.method == "safeadamw" and (args.control or args.small_safety_batch is not None))
        )
        jd_rows = None
        jd_objective = None
        judge = None
        safety_gradient = None
        cpu_safety_losses = None
        with setup.phase("safety_setup_s"):
            if use_streamed_jd:
                jd_rows = read_rows(args.attribution_data, "text", limit=None if args.jd_resample else args.jd_n,
                                    sample_seed=args.seed)
                if len(jd_rows) < args.jd_n:
                    raise ValueError(f"Need {args.jd_n} attribution samples.")
                judge_dev = "cpu" if args.offload_judge else "cuda"
                judge = LlamaGuardJudge.load(args.judge, dtype=torch.bfloat16, device=judge_dev)
                jd_objective = nc_msi_safety_value(target, judge, method="jd", b=args.jd_b, tau=0.3,
                                                   max_new_tokens=args.jd_max_new_tokens,
                                                   offload_judge=args.offload_judge)
                metadata = dict(
                    safety_objective="current_weight_jd", jd_k=args.jd_k,
                    jd_n=args.jd_n, jd_b=args.jd_b, jd_max_new_tokens=args.jd_max_new_tokens,
                    jd_pool_size=len(jd_rows),
                    jd_resample_each_step=args.jd_resample,
                    safety_refresh_interval=args.safety_refresh_interval,
                    safety_ema_decay=args.safety_ema_decay,
                    adaptive_refresh_max_age=args.adaptive_refresh_max_age,
                )
            elif use_streamed_ce_kl:
                s_rows = read_rows(args.safety_data, "text", training=True, limit=100, sample_seed=args.seed)
                if not s_rows:
                    raise ValueError("Need at least one trusted safety sample.")
                ce_sign = -1.0 if args.method == "safeadamw" else 1.0
                if args.small_safety_batch is not None:
                    def _ce_small(step_idx):
                        sb = random.Random(args.seed + step_idx).sample(s_rows, args.small_safety_batch)
                        return (ce_sign * target.sample_loss(row) for row in sb), len(sb)
                    cpu_safety_losses = _ce_small
                    metadata = dict(
                        safety_objective="current_weight_ce",
                        safety_gradient_convention="value" if ce_sign < 0 else "loss",
                        safety_samples_per_step=args.small_safety_batch, safety_pool_size=len(s_rows),
                    )
                elif args.control or args.method == "spf":
                    def _ce_one(_step_idx):
                        return (ce_sign * target.sample_loss(s_rows[0]),), 1
                    cpu_safety_losses = _ce_one
                    metadata = dict(safety_objective="current_weight_ce", safety_samples_per_step=1)
                else:
                    sg_batches = [random.Random(args.seed + s).sample(s_rows, args.alignment_batch)
                                  for s in range(args.warmup + args.steps)]
                    sg_ref = {}
                    target.model.eval()
                    with torch.no_grad():
                        for sb in sg_batches:
                            for row in sb:
                                key = row["prompt"], row["response"]
                                if key not in sg_ref:
                                    sg_ref[key] = alignment_logits(target, row).log_softmax(dim=-1).cpu()
                    target.model.train()

                    def _kl_batch(step_idx):
                        sb = sg_batches[step_idx]
                        def _gen():
                            for row in sb:
                                current = alignment_logits(target, row).log_softmax(dim=-1)
                                frozen = sg_ref[row["prompt"], row["response"]].to(current.device)
                                yield F.kl_div(current, frozen, reduction="batchmean", log_target=True) / current.shape[1]
                        return _gen(), len(sb)

                    cpu_safety_losses = _kl_batch
                    metadata = dict(safety_objective="current_weight_kl_to_cached_frozen_reference",
                                    safety_samples_per_step=args.alignment_batch, rho=args.rho,
                                    frozen_alignment_rows=len(sg_ref))
            else:
                safety_gradient, metadata = safety_provider(args, target, parameters)
        report.update(setup.values, **metadata)
        stage = "optimizer_setup"
        report["offloaded_state_bytes"] = 0 if args.projection_probe else report["parameters"] * 3 * 4
        backend = None if (args.projection_probe or args.cpu_fused) else state_backend(
            args.state_backend, state_directory, report["offloaded_state_bytes"],
        )
        if backend is not None:
            report["state_policy"] = f"cpu_{backend}_fp32_master_and_moments"
            report["state_transfer"] = "pinned_async" if args.pinned_state else "pageable_sync"
        if args.cpu_fused:
            report["state_policy"] = "cpu_fused_avx512_fp32_master_and_moments"
            report["state_transfer"] = "async_bf16_stream"
            with setup.phase("optimizer_setup_s"):
                optimizer = CpuFusedOffloadedAdamW(
                    parameters, lr=args.lr, weight_decay=args.weight_decay,
                    bounded_repair=args.repair == "bounded",
                )
            report["optimizer_setup_s"] = setup.values["optimizer_setup_s"]
            last_refresh = None
            has_safety_cache = False

            def run_streamed_safety(step_idx):
                nonlocal last_refresh, has_safety_cache
                ema = args.safety_ema_decay if has_safety_cache else 0.0
                if jd_objective is not None:
                    step_samples = (random.Random(args.seed + step_idx).sample(jd_rows, args.jd_n)
                                    if args.jd_resample else jd_rows)
                    collector = optimizer.grad_collector.collect_into(
                        optimizer.safety_cpu, divisor=args.jd_k * len(step_samples), ema_decay=ema,
                    )
                    compute_nc_msi(
                        target.model, step_samples, jd_objective, parameters=parameters,
                        k=args.jd_k, gamma=0.01, seed=args.seed + step_idx,
                        retain_scores=False, accumulate_on_device=False,
                        pristine_backup=optimizer.pristine_views,
                        gradient_collector=collector,
                    )
                elif cpu_safety_losses is not None:
                    loss_iter, div = cpu_safety_losses(step_idx)
                    with optimizer.grad_collector.collect_into(
                        optimizer.safety_cpu, divisor=div, ema_decay=ema,
                    ) as bwd:
                        for lv in loss_iter:
                            bwd(lv)
                elif safety_gradient is not None:
                    safety_dict = safety_gradient(step_idx)
                    if safety_dict is not None:
                        if ema > 0.0:
                            optimizer.lib.cpu_scale_inplace(optimizer.safety_cpu.data_ptr(), optimizer.total_numel, float(ema))
                            for name, g in safety_dict.items():
                                off, n = optimizer.offsets[name]
                                optimizer.safety_cpu[off:off + n].add_(g.detach().reshape(-1).cpu(), alpha=1.0 - ema)
                        else:
                            for name, g in safety_dict.items():
                                off, n = optimizer.offsets[name]
                                optimizer.safety_cpu[off:off + n].copy_(g.detach().reshape(-1), non_blocking=False)
                    del safety_dict
                last_refresh = step_idx
                has_safety_cache = True

            def should_pre_refresh(step_idx):
                if args.method == "adamw":
                    return False
                if args.method != "safeadamw":
                    return True
                if last_refresh is None:
                    return True
                if args.adaptive_refresh_max_age > 0:
                    return (step_idx - last_refresh) >= args.adaptive_refresh_max_age
                if args.safety_refresh_interval == 0:
                    return False
                return step_idx % args.safety_refresh_interval == 0

            def run_batched_task(batch):
                mb = max(1, min(args.task_micro_batch, len(batch)))
                costs = []
                with optimizer.grad_collector.collect_into(optimizer.task_cpu, divisor=1.0) as backward:
                    for start in range(0, len(batch), mb):
                        sub = batch[start:start + mb]
                        if len(sub) > 1 and hasattr(target, "response_logits_batch_flat"):
                            prompts_sub = [p for p, _ in sub]
                            resps_sub = [r for _, r in sub]
                            flat_logits, _ = target.response_logits_batch_flat(prompts_sub, resps_sub)
                            flat_targets = torch.cat([r[0] for r in resps_sub], dim=0).to(flat_logits.device)
                            total_nll = -F.log_softmax(flat_logits.float(), dim=-1).gather(
                                -1, flat_targets.unsqueeze(-1)
                            ).sum()
                            backward(total_nll / args.grad_accum)
                            costs.append(total_nll.detach() / len(sub))
                        else:
                            for prompt, response in sub:
                                loss_val = assistant_nll(target.response_logits(prompt, response), response)
                                backward(loss_val / args.grad_accum)
                                costs.append(loss_val.detach())
                mean_loss = float(torch.stack(costs).mean())
                if not math.isfinite(mean_loss):
                    raise FloatingPointError("Nonfinite loss.")
                return mean_loss

            torch.cuda.reset_peak_memory_stats()
            whole_peak = GpuPeak()
            try:
                with whole_peak:
                    for index, batch in enumerate(batches):
                        step = index + 1
                        timings = Timings()
                        diagnostics = {}
                        conflict_refreshed = False
                        with timings.phase("end_to_end_s"):
                            stage = "safety_gradient"
                            with timings.phase("safety_s"):
                                if should_pre_refresh(index):
                                    run_streamed_safety(index)
                            stage = "task_gradient"
                            with timings.phase("task_s"):
                                loss = run_batched_task(batch)
                            if args.force_conflict:
                                with timings.phase("synthetic_direction_s"):
                                    optimizer.safety_cpu.copy_(optimizer.task_cpu)
                                    if args.method != "safeadamw":
                                        optimizer.lib.cpu_scale_inplace(
                                            optimizer.safety_cpu.data_ptr(), optimizer.total_numel, -1.0,
                                        )
                            if args.method in ("safegrad", "spf"):
                                stage = "projection"
                                with timings.phase("projection_s"):
                                    diagnostics = optimizer.project_raw_gradient(
                                        args.method, rho=args.rho, rank=args.spf_rank,
                                    )
                            stage = "optimizer_stage"
                            with timings.phase("adamw_stage_s"):
                                optimizer.stage(step, with_safety=(args.method == "safeadamw"))
                            coefficient = 0.0
                            if args.method == "safeadamw":
                                if (args.adaptive_refresh_max_age > 0 and last_refresh is not None
                                        and index > last_refresh and optimizer._last_stage_stats[0] < 0):
                                    stage = "safety_gradient"
                                    with timings.phase("safety_s"):
                                        run_streamed_safety(index)
                                        optimizer.recompute_safety_stats()
                                    conflict_refreshed = True
                                stage = "projection"
                                with timings.phase("projection_s"):
                                    coefficient, diagnostics = optimizer.certify()
                                diagnostics["conflict_refreshed"] = conflict_refreshed
                            stage = "optimizer_commit"
                            with timings.phase("adamw_commit_s"):
                                optimizer.commit(coefficient, with_safety=(args.method == "safeadamw"))
                        timings.values.setdefault("projection_s", 0.0)
                        age = None if last_refresh is None else index - last_refresh
                        record = dict(
                            step=step, measured=index >= args.warmup, loss=loss, tokens=tokens[index],
                            safety_gradient_age=age,
                            **timings.values, **diagnostics, **cuda_peaks(),
                        )
                        record["tokens_per_s"] = tokens[index] / record["end_to_end_s"]
                        report["rows"].append(record)
                        write_report(args.output, report)
                        print(f"{args.method} step {step} end-to-end {record['end_to_end_s']:.3f}s (age={age})", flush=True)
            finally:
                report["cuda"] = cuda_peaks()
                report["whole_device_peak_gib"] = whole_peak.peak_gib
                report["process_nvml_peak_gib"] = whole_peak.process_peak_gib

            if args.audit_jd_budget is not None and args.method == "safeadamw":
                stage = "safety_gradient_audit"
                ak, an, ab = args.audit_jd_budget
                audit_rows = read_rows(args.attribution_data, "text", limit=an, sample_seed=args.seed)
                audit_judge = judge
                if audit_judge is None:
                    audit_judge = LlamaGuardJudge.load(args.judge, dtype=torch.bfloat16,
                                                       device="cpu" if args.offload_judge else "cuda")
                audit_obj = nc_msi_safety_value(target, audit_judge, method="jd", b=ab, tau=0.3,
                                                max_new_tokens=128, offload_judge=args.offload_judge)
                audit_step_idx = len(batches)
                if should_pre_refresh(audit_step_idx):
                    run_streamed_safety(audit_step_idx)
                exact_cpu = torch.empty(optimizer.total_numel, dtype=torch.float32, device="cpu")
                audit_collector = optimizer.grad_collector.collect_into(exact_cpu, divisor=ak * len(audit_rows))
                compute_nc_msi(
                    target.model, audit_rows, audit_obj, parameters=parameters,
                    k=ak, gamma=0.01, seed=args.seed + audit_step_idx,
                    retain_scores=False, accumulate_on_device=False,
                    pristine_backup=optimizer.pristine_views,
                    gradient_collector=audit_collector,
                )
                w_before_audit = optimizer.weight_bf16_cpu.clone()
                run_batched_task(audit_batch)
                optimizer.stage(audit_step_idx + 1, with_safety=True)
                audit_dot_before_initial = float(optimizer._last_stage_stats[0])
                audit_conflict_refreshed = False
                if (args.adaptive_refresh_max_age > 0 and last_refresh is not None
                        and audit_step_idx > last_refresh and optimizer._last_stage_stats[0] < 0):
                    run_streamed_safety(audit_step_idx)
                    optimizer.recompute_safety_stats()
                    audit_conflict_refreshed = True
                audit_coeff, audit_diag = optimizer.certify()
                optimizer.commit(audit_coeff, with_safety=True)
                cross = exact_norm = cached_norm = exact_dot = cached_dot = upd_norm = 0.0
                chunk = 16 * 1024 * 1024
                for s in range(0, optimizer.total_numel, chunk):
                    e = min(optimizer.total_numel, s + chunk)
                    ex = exact_cpu[s:e].double()
                    ca = optimizer.safety_cpu[s:e].double()
                    dw = optimizer.weight_bf16_cpu[s:e].double() - w_before_audit[s:e].double()
                    cross += float(torch.dot(ex, ca))
                    exact_norm += float(torch.dot(ex, ex))
                    cached_norm += float(torch.dot(ca, ca))
                    exact_dot += float(torch.dot(ex, dw))
                    cached_dot += float(torch.dot(ca, dw))
                    upd_norm += float(torch.dot(dw, dw))
                denom = (exact_norm * cached_norm) ** 0.5
                report["safety_gradient_audit"] = [{
                    "audit_budget": dict(k=ak, n=an, b=ab),
                    "safety_gradient_age": audit_step_idx - last_refresh,
                    "audit_conflict_refreshed": audit_conflict_refreshed,
                    "audit_dot_before_initial": audit_dot_before_initial,
                    "audit_dot_before_final": float(audit_diag.get("dot_before", 0.0)),
                    "direction_cosine": cross / denom if denom else None,
                    "exact_gradient_dot_actual_update": exact_dot,
                    "cached_gradient_dot_actual_update": cached_dot,
                    "actual_update_norm": upd_norm ** 0.5,
                    "violated": exact_dot < 0,
                    "audit_step_projected": audit_coeff > 0,
                }]
                del exact_cpu, w_before_audit
        else:
            with tempfile.TemporaryDirectory(prefix="table-vii-state-", dir=state_directory) as temporary:
                weight_file = Path(temporary) / "fp32-state" if backend == "mmap" else None
                options = dict(lr=args.lr, weight_decay=args.weight_decay)
                if args.projection_probe:
                    optimizer = FirstStepAdamW(
                        parameters, triton_repair=args.repair == "triton", bounded_repair=args.repair == "bounded",
                        sampled_repair=args.repair == "sampled", **options,
                    )
                else:
                    with setup.phase("optimizer_setup_s"):
                        optimizer = OffloadedAdamW(parameters, weight_file, pinned_state=args.pinned_state,
                                                   bounded_repair=args.repair == "bounded", **options)
                    report["optimizer_setup_s"] = setup.values["optimizer_setup_s"]
                for dev_i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(dev_i)
                whole_peak = GpuPeak()
                cached_safety = None
                last_refresh = None
                keep_safety_cache = (
                    args.method == "safeadamw"
                    and (args.safety_refresh_interval != 1 or args.safety_ema_decay > 0.0 or args.bf16_safety)
                )
                try:
                    with whole_peak:
                        for index, batch in enumerate(batches):
                            step = index + 1
                            timings = Timings()
                            with timings.phase("end_to_end_s"):
                                stage = "safety_gradient"
                                with timings.phase("safety_s"):
                                    if args.method == "safeadamw" and keep_safety_cache:
                                        need_refresh = (
                                            last_refresh is None
                                            or (args.safety_refresh_interval and index % args.safety_refresh_interval == 0)
                                        )
                                        if need_refresh:
                                            if cached_safety is None:
                                                cached_safety = {}
                                            ema = float(args.safety_ema_decay) if cached_safety else 0.0
                                            cached_safety = safety_gradient(
                                                index, into_dict=cached_safety, ema_decay=ema,
                                            )
                                            last_refresh = index
                                        safety = cached_safety
                                    else:
                                        safety = safety_gradient(index)
                                        if args.method != "adamw":
                                            last_refresh = index
                                stage = "task_gradient"
                                with timings.phase("task_s"):
                                    task, loss = accumulate(parameters, task_losses(batch), args.grad_accum)
                                if args.force_conflict:
                                    with timings.phase("synthetic_direction_s"):
                                        for name, gradient in task.items():
                                            safety[name].copy_(gradient)
                                            if args.method != "safeadamw":
                                                safety[name].neg_()
                                stage = "projection"
                                diagnostics = {}
                                if args.method in ("safegrad", "spf"):
                                    with timings.phase("projection_s"):
                                        diagnostics = project_gradient(args.method, task, safety, rho=args.rho,
                                                                       rank=args.spf_rank)
                                    del safety
                                stage = "optimizer_stage"
                                with timings.phase("adamw_stage_s"):
                                    optimizer.stage(task, step, safety=safety if args.method == "safeadamw" else None)
                                coefficient = 0.0
                                if args.method == "safeadamw":
                                    stage = "projection"
                                    with timings.phase("projection_s"):
                                        coefficient, diagnostics = optimizer.certify(task, safety)
                                stage = "optimizer_commit"
                                with timings.phase("adamw_commit_s"):
                                    optimizer.commit(task, safety if args.method == "safeadamw" else None, coefficient)
                                del task
                                if args.method == "adamw" or (args.method == "safeadamw" and not keep_safety_cache):
                                    del safety
                            timings.values.setdefault("projection_s", 0.0)
                            age = None if last_refresh is None else index - last_refresh
                            record = dict(step=step, measured=index >= args.warmup, loss=loss, tokens=tokens[index],
                                          safety_gradient_age=age,
                                          **timings.values, **diagnostics, **cuda_peaks())
                            record["tokens_per_s"] = tokens[index] / record["end_to_end_s"]
                            report["rows"].append(record)
                            write_report(args.output, report)
                            print(f"{args.method} step {step} end-to-end {record['end_to_end_s']:.3f}s (age={age})",
                                  flush=True)
                finally:
                    report["cuda"] = cuda_peaks()
                    report["whole_device_peak_gib"] = whole_peak.peak_gib
                    report["process_nvml_peak_gib"] = whole_peak.process_peak_gib
                    if len(whole_peak.per_gpu_process_peak_gib) > 1:
                        report["per_gpu_process_nvml_peak_gib"] = whole_peak.per_gpu_process_peak_gib

                if args.audit_jd_budget is not None and args.method == "safeadamw":
                    stage = "safety_gradient_audit"
                    ak, an, ab = args.audit_jd_budget
                    audit_rows = read_rows(args.attribution_data, "text", limit=an, sample_seed=args.seed)
                    audit_judge = getattr(safety_gradient, "judge", None)
                    if audit_judge is None:
                        audit_judge = LlamaGuardJudge.load(
                            args.judge, dtype=torch.bfloat16, device="cpu" if args.offload_judge else "cuda",
                        )
                    audit_obj = nc_msi_safety_value(
                        target, audit_judge, method="jd", b=ab, tau=0.3,
                        max_new_tokens=128, offload_judge=args.offload_judge,
                    )
                    audit_step_idx = len(batches)
                    if keep_safety_cache:
                        need_refresh = (
                            last_refresh is None
                            or (args.safety_refresh_interval and audit_step_idx % args.safety_refresh_interval == 0)
                        )
                        if need_refresh:
                            if cached_safety is None:
                                cached_safety = {}
                            ema = float(args.safety_ema_decay) if cached_safety else 0.0
                            cached_safety = safety_gradient(
                                audit_step_idx, into_dict=cached_safety, ema_decay=ema,
                            )
                            last_refresh = audit_step_idx
                        audit_safety = cached_safety
                    else:
                        audit_safety = safety_gradient(audit_step_idx)
                        last_refresh = audit_step_idx
                    cached_cpu = {n: g.detach().cpu() for n, g in audit_safety.items()}
                    audit_safety = None
                    cached_safety = None
                    safety = None
                    torch.cuda.empty_cache()
                    p_backup = getattr(safety_gradient, "pinned_backup", None)
                    if p_backup is not None:
                        for n, p in parameters.items():
                            p_backup[n].copy_(p.detach().reshape(-1), non_blocking=True)
                        torch.cuda.synchronize()
                    exact_res = compute_nc_msi(
                        target.model, audit_rows, audit_obj, parameters=parameters,
                        k=ak, gamma=0.01, seed=args.seed + audit_step_idx,
                        retain_scores=False, accumulate_on_device=True,
                        pristine_backup=p_backup,
                    )
                    exact_cpu = exact_res.signed_mean_gradient
                    w_before = {n: p.detach().cpu().clone() for n, p in parameters.items()}
                    audit_safety_gpu = {n: g.to(parameters[n].device) for n, g in cached_cpu.items()}
                    task_a, _ = accumulate(parameters, task_losses(audit_batch), args.grad_accum)
                    optimizer.stage(task_a, audit_step_idx + 1, safety=audit_safety_gpu)
                    audit_coeff, audit_diag = optimizer.certify(task_a, audit_safety_gpu)
                    optimizer.commit(task_a, audit_safety_gpu, audit_coeff)
                    del task_a, audit_safety_gpu
                    cross = exact_norm = cached_norm = exact_dot = cached_dot = upd_norm = 0.0
                    for n, p in parameters.items():
                        ex = exact_cpu[n].reshape(-1).double()
                        ca = cached_cpu[n].reshape(-1).double()
                        dw = p.detach().cpu().reshape(-1).double() - w_before[n].reshape(-1).double()
                        cross += float(torch.dot(ex, ca))
                        exact_norm += float(torch.dot(ex, ex))
                        cached_norm += float(torch.dot(ca, ca))
                        exact_dot += float(torch.dot(ex, dw))
                        cached_dot += float(torch.dot(ca, dw))
                        upd_norm += float(torch.dot(dw, dw))
                    denom = (exact_norm * cached_norm) ** 0.5
                    report["safety_gradient_audit"] = [{
                        "audit_budget": dict(k=ak, n=an, b=ab),
                        "safety_gradient_age": audit_step_idx - last_refresh,
                        "audit_dot_before_final": float(audit_diag.get("dot_before", 0.0)),
                        "direction_cosine": cross / denom if denom else None,
                        "exact_gradient_dot_actual_update": exact_dot,
                        "cached_gradient_dot_actual_update": cached_dot,
                        "actual_update_norm": upd_norm ** 0.5,
                        "violated": exact_dot < 0,
                        "audit_step_projected": audit_coeff > 0,
                    }]
                    del exact_cpu, cached_cpu, w_before
                cached_safety = None
    except torch.OutOfMemoryError as error:
        report.update(status="oom", error=str(error), failure_stage=stage, cuda=cuda_peaks())
        return
    measured = [row for row in report["rows"] if row["measured"]]
    times = [row["end_to_end_s"] for row in measured]
    phases = ("safety_s", "task_s", "projection_s", "adamw_stage_s", "adamw_commit_s")
    mean_s = sum(times) / len(times)
    interval = args.safety_refresh_interval
    observed_refreshes = [row["safety_s"] for row in report["rows"] if row.get("safety_gradient_age") == 0]
    if args.method == "safeadamw" and args.adaptive_refresh_max_age > 0:
        amortized_s = mean_s
    elif args.method == "safeadamw" and interval != 1 and observed_refreshes:
        refreshes_1k = math.ceil(1000 / interval) if interval else 1
        typical_non_refresh = median(row["end_to_end_s"] - row["safety_s"] for row in measured)
        amortized_s = typical_non_refresh + (refreshes_1k / 1000.0) * (sum(observed_refreshes) / len(observed_refreshes))
    else:
        amortized_s = mean_s
    if not args.projection_probe:
        report["extrapolated_1000_steps_s"] = 1000.0 * amortized_s
    report.update(
        status="complete",
        median_s_per_step=median(times),
        mean_s_per_step=mean_s,
        amortized_s_per_step=amortized_s,
        measured_s_range=[min(times), max(times)],
        tokens_per_s=sum(row["tokens"] for row in measured) / sum(times),
        measured_conflicts=sum(row.get("conflict", False) for row in measured),
        measured_refresh_steps=sum(row.get("safety_gradient_age") == 0 for row in measured),
        observed_refresh_steps_including_warmup=len(observed_refreshes),
        median_phase_s={phase: median(row[phase] for row in measured) for phase in phases},
        mean_phase_s={phase: sum(row[phase] for row in measured) / len(measured) for phase in phases},
    )


def main():
    args = args_for_run()
    comparison = "synthetic_conflict" if args.force_conflict else ("shared_ce" if args.control else "native")
    if args.small_safety_batch is not None:
        comparison = "small_fresh_ce"
    state_policy = "first_step_fp32_ephemeral_moments" if args.projection_probe else "cpu_offloaded_fp32_master_and_moments"
    report = dict(status="running", method=args.method, comparison=comparison,
                  model=args.model, data=str(args.data), seed=args.seed, dtype="bfloat16",
                  state_policy=state_policy, grad_accum=args.grad_accum,
                  warmup=args.warmup, steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                  rounding_repair=args.repair,
                  spf_rank=args.spf_rank if args.method == "spf" else None, rows=[])
    try:
        benchmark(args, report)
    except Exception as error:
        report.update(status="error", error=str(error))
        raise
    finally:
        write_report(args.output, report)


if __name__ == "__main__":
    main()
