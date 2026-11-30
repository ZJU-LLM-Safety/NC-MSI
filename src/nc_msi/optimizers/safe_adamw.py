from collections.abc import Mapping
import math

import torch

from .masked_adamw import MaskedAdamW, _Candidate, _sum_scalars


class SafeAdamW(MaskedAdamW):
    def __init__(self, named_parameters, *, signed_safety_gradient, gradient_convention="safety_value",
                 cache_selected_safety=False, selected_safety_gradient=False, bounded_rounding_repair=False, **kwargs):
        if gradient_convention != "safety_value":
            raise ValueError("SafeAdamW requires signed safety-value gradients.")
        if not callable(signed_safety_gradient) and not isinstance(signed_safety_gradient, Mapping):
            raise TypeError("Supply a signed safety-gradient mapping or callable.")
        if cache_selected_safety and callable(signed_safety_gradient):
            raise ValueError("Selected safety caching requires a fixed mapping.")
        self.signed_safety_gradient = signed_safety_gradient
        self.selected_safety_gradient = selected_safety_gradient
        self.cache_selected_safety = cache_selected_safety
        self.bounded_rounding_repair = bounded_rounding_repair
        self._safety_cache = {}
        self._safety_norm_cache = {}
        self._cuda_projection_unavailable = False
        super().__init__(named_parameters, **kwargs)

    def set_masks(self, *, masks=None, indices=None):
        super().set_masks(masks=masks, indices=indices)
        self._safety_cache.clear()
        self._safety_norm_cache.clear()

    def _safety_direction_for(self, name, parameter, indices, target_numel, target_dtype):
        source = self.signed_safety_gradient
        gradient = source(name) if callable(source) else source.get(name)
        expected = (target_numel,) if self.selected_safety_gradient else parameter.shape
        if not torch.is_tensor(gradient) or gradient.shape != expected or not gradient.is_floating_point():
            raise ValueError(f"{name}: missing or incompatible signed safety gradient.")
        if self.cache_selected_safety:
            cached = self._safety_cache.get(name)
            if cached is not None and cached[0] is gradient and cached[1] == gradient._version:
                if cached[2].device == parameter.device and cached[2].dtype == target_dtype:
                    return cached[2]
        selected = gradient.detach().reshape(-1)
        if indices is not None and not self.selected_safety_gradient:
            selected = selected.index_select(0, indices.to(selected.device))
        selected = selected.to(device=parameter.device, dtype=target_dtype).contiguous()
        if self.cache_selected_safety:
            self._safety_cache[name] = (gradient, gradient._version, selected)
        return selected

    def _safety_direction(self, candidate):
        return self._safety_direction_for(
            candidate.name, candidate.parameter, candidate.indices,
            candidate.delta.numel(), candidate.delta.dtype,
        )

    def _safety_norm(self, name, direction, precise):
        if not self.cache_selected_safety or direction.is_inference():
            return torch.dot(precise, precise)
        cached = self._safety_norm_cache.get(name)
        version = direction._version
        if cached is not None and cached[0] is direction and cached[1] == version:
            return cached[2]
        norm = torch.dot(precise, precise)
        self._safety_norm_cache[name] = (direction, version, norm)
        return norm

    @staticmethod
    def _project_weight(candidate, direction, coefficient):
        if coefficient <= torch.finfo(candidate.delta.dtype).max:
            return torch.add(candidate.delta, direction, alpha=coefficient).add_(candidate.center)
        projected = candidate.delta.double().add_(direction.double(), alpha=coefficient)
        return projected.add_(candidate.center).to(candidate.delta.dtype)

    def _evaluate(self, candidates, directions, coefficient):
        dots = []
        for c, direction in zip(candidates, directions):
            before = c.before
            if before is None:
                flat = c.parameter.detach().view(-1)
                before = flat if c.indices is None else flat.index_select(0, c.indices)
            updated = self._project_weight(c, direction, coefficient).to(before.dtype)
            delta = updated.to(torch.float64, copy=True).sub_(before)
            dots.append(torch.dot(delta, direction.to(torch.float64)))
        return _sum_scalars(dots)

    @staticmethod
    def _search(evaluate, nominal, dot_after, norm):
        attempts = 0
        lower = nominal
        margin = max(-dot_after / norm, nominal * 1e-6, math.ulp(nominal))
        feasible = None
        for _ in range(64):
            upper = nominal + margin
            trial_dot = evaluate(upper)
            attempts += 1
            if not math.isfinite(trial_dot):
                break
            if trial_dot >= 0:
                feasible, dot_after = upper, trial_dot
                break
            lower = upper
            margin *= 2
        else:
            raise FloatingPointError("Could not represent a feasible SafeAdamW update.")
        for _ in range(24 if feasible is None else 8):
            midpoint = lower + (upper - lower) / 2
            trial_dot = evaluate(midpoint)
            attempts += 1
            if not math.isfinite(trial_dot):
                upper = midpoint
            elif trial_dot >= 0:
                upper = midpoint
                feasible, dot_after = midpoint, trial_dot
            else:
                lower = midpoint
        if feasible is None:
            raise FloatingPointError("Could not represent a finite feasible SafeAdamW update.")
        return feasible, dot_after, attempts

    @staticmethod
    def _try_bounded_repair(reference, nominal, rounded_dot, norm, raw_dot):
        tolerance = 0.05 * max(abs(raw_dot), abs(rounded_dot))
        previous, previous_dot = nominal, rounded_dot
        lower, lower_dot = nominal, rounded_dot
        upper = None
        guess = nominal + max(-1.05 * rounded_dot / norm, nominal * 1e-6, math.ulp(nominal))
        for attempts in range(1, 6):
            trial_dot = reference(guess)
            if not math.isfinite(trial_dot):
                break
            if 0 <= trial_dot <= tolerance:
                return guess, trial_dot, attempts
            if trial_dot < 0:
                lower, lower_dot = guess, trial_dot
            else:
                upper, upper_dot = guess, trial_dot
            if upper is not None:
                fraction = max(0.05, min(0.95, (-lower_dot + 0.5 * tolerance) / (upper_dot - lower_dot)))
                next_guess = lower + fraction * (upper - lower)
            else:
                interval = guess - previous
                slope = trial_dot - previous_dot
                predicted = (-trial_dot + 0.5 * tolerance) * interval / slope if slope > 0 else interval
                next_guess = guess + max(0.25 * interval, min(4 * interval, predicted))
            if next_guess == guess:
                break
            previous, previous_dot = guess, trial_dot
            guess = next_guess
        return None, None, attempts

    @staticmethod
    def _fast_sep_repair(reducer, reference, nominal, dot_after, norm, raw_dot, *, total_selected, bounded=False):
        """0.4ms strided root-finder + 13ms single-trial Triton certified rounding repair."""
        fmax = torch.finfo(torch.float32).max
        ulp = math.ulp(nominal)
        tolerance = 0.05 * max(abs(raw_dot), abs(dot_after)) if bounded else 0.0
        attempts = 0

        def eval_one(c):
            nonlocal attempts
            attempts += 1
            if not math.isfinite(c) or c > fmax:
                return reference(c)
            res = reducer.evaluate_many_sep([c], stride=1)
            if res is None:
                return reference(c)
            cert = reducer.certify_sep(*res[0])
            return reference(c) if cert is None else cert

        c_est = None
        est_lo = nominal
        est_hi = None
        stride = 251 if total_selected >= (1 << 20) else 1
        if stride > 1:
            base = max(-dot_after / norm if norm > 0 else 0.0, nominal * 1e-4, ulp)
            scales = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 16384.0, 65536.0)
            shift = base
            prev_c, prev_d = nominal, dot_after
            target_d = 0.45 * tolerance
            for _ in range(4):
                s_trials = [nominal + shift * s for s in scales if math.isfinite(nominal + shift * s) and nominal + shift * s <= fmax]
                if not s_trials:
                    break
                s_res = reducer.evaluate_many_sep(s_trials, stride=stride)
                if s_res is None:
                    break
                s_dots = [d * stride for d, _ in s_res]
                found = False
                for c_val, d_val in zip(s_trials, s_dots):
                    if not math.isfinite(d_val):
                        break
                    if d_val >= target_d:
                        est_hi = c_val
                        if d_val > prev_d:
                            c_est = prev_c + (target_d - prev_d) / (d_val - prev_d) * (c_val - prev_c)
                        else:
                            c_est = c_val
                        found = True
                        break
                    prev_c, prev_d = c_val, d_val
                    est_lo = c_val
                if found:
                    break
                shift *= 131072.0
            if est_hi is not None and est_hi > est_lo:
                step_s = (est_hi - est_lo) / 9.0
                if step_s > 0:
                    r_trials = [est_lo + step_s * i for i in range(1, 9)]
                    r_res = reducer.evaluate_many_sep(r_trials, stride=stride)
                    if r_res is not None:
                        r_dots = [d * stride for d, _ in r_res]
                        p_c, p_d = est_lo, prev_d
                        for c_val, d_val in zip(r_trials, r_dots):
                            if d_val >= target_d:
                                if d_val > p_d:
                                    c_est = p_c + (target_d - p_d) / (d_val - p_d) * (c_val - p_c)
                                else:
                                    c_est = c_val
                                break
                            p_c, p_d = c_val, d_val

        lower, lower_dot = nominal, dot_after
        upper, upper_dot = None, None
        feasible, feasible_dot = None, None

        if c_est is not None and math.isfinite(c_est) and c_est > nominal:
            d = eval_one(c_est)
            if math.isfinite(d):
                if bounded and 0 <= d <= tolerance:
                    return c_est, d, attempts
                if d >= 0:
                    upper, upper_dot = c_est, d
                    feasible, feasible_dot = c_est, d
                else:
                    lower, lower_dot = c_est, d

        if upper is None:
            margin = max((c_est - nominal) * 0.25 if (c_est is not None and c_est > nominal) else 0.0,
                         -lower_dot / norm if norm > 0 else 0.0, nominal * 1e-6, ulp)
            for _ in range(64):
                cand = lower + margin
                d = eval_one(cand)
                if not math.isfinite(d):
                    upper = cand
                    break
                if bounded and 0 <= d <= tolerance:
                    return cand, d, attempts
                if d >= 0:
                    upper, upper_dot = cand, d
                    feasible, feasible_dot = cand, d
                    break
                lower, lower_dot = cand, d
                margin *= 2.0
            else:
                return None

        if lower == nominal and est_lo > nominal and est_lo < upper:
            cand_lo = max(nominal, upper - 0.15 * (upper - nominal))
            d_lo = eval_one(cand_lo)
            if math.isfinite(d_lo):
                if bounded and 0 <= d_lo <= tolerance:
                    return cand_lo, d_lo, attempts
                if d_lo >= 0:
                    upper, upper_dot = cand_lo, d_lo
                    feasible, feasible_dot = cand_lo, d_lo
                else:
                    lower, lower_dot = cand_lo, d_lo

        max_iters = 5 if bounded else (24 if feasible is None else 8)
        for _ in range(max_iters):
            if upper <= lower:
                break
            if upper_dot is not None and upper_dot > lower_dot and bounded:
                frac = max(0.05, min(0.95, (-lower_dot + 0.5 * tolerance) / (upper_dot - lower_dot)))
                mid = lower + frac * (upper - lower)
            else:
                mid = lower + (upper - lower) / 2.0
            if mid == lower or mid == upper:
                break
            d = eval_one(mid)
            if not math.isfinite(d):
                upper, upper_dot = mid, None
            elif d >= 0:
                upper, upper_dot = mid, d
                feasible, feasible_dot = mid, d
                if bounded and d <= tolerance:
                    return feasible, feasible_dot, attempts
            else:
                lower, lower_dot = mid, d

        if feasible is not None and math.isfinite(feasible_dot) and feasible_dot >= 0:
            return feasible, feasible_dot, attempts
        return None

    def _repair(self, candidates, directions, nominal, dot_after, norm, raw_dot, *, reducer=None):
        def reference(coefficient):
            return self._evaluate(candidates, directions, coefficient)

        if reducer is None and not self._cuda_projection_unavailable:
            first_ref = candidates[0].before if candidates[0].before is not None else candidates[0].parameter
            if first_ref.is_cuda and first_ref.dtype == torch.bfloat16:
                from ._cuda_projection import RoundedDot
                reducer = RoundedDot.create(candidates, directions)

        if reducer is not None and not reducer.unavailable:
            try:
                fast = self._fast_sep_repair(
                    reducer, reference, nominal, dot_after, norm, raw_dot,
                    total_selected=reducer.total_size, bounded=self.bounded_rounding_repair,
                )
                if fast is not None:
                    return fast
            finally:
                if reducer.unavailable:
                    self._cuda_projection_unavailable = True

        early_attempts = 0
        if self.bounded_rounding_repair:
            coefficient, exact_dot, early_attempts = self._try_bounded_repair(
                reference, nominal, dot_after, norm, raw_dot,
            )
            if coefficient is not None:
                return coefficient, exact_dot, early_attempts

        try:
            coefficient, exact_dot, attempts = self._search_certified(
                reference, reducer, nominal, dot_after, norm,
            )
        finally:
            if reducer is not None and reducer.unavailable:
                self._cuda_projection_unavailable = True
        return coefficient, exact_dot, early_attempts + attempts

    @staticmethod
    def _search_certified(reference, reducer, nominal, dot_after, norm):
        search = SafeAdamW._search
        if reducer is None:
            return search(reference, nominal, dot_after, norm)
        used_cuda = False

        def trial(coefficient):
            nonlocal used_cuda
            dot = reducer.evaluate(coefficient)
            if dot is None:
                return reference(coefficient)
            used_cuda = True
            return dot

        try:
            coefficient, exact_dot, attempts = search(trial, nominal, dot_after, norm)
        except FloatingPointError:
            if not used_cuda:
                raise
        else:
            if used_cuda:
                exact_dot = reference(coefficient)
            if math.isfinite(exact_dot) and exact_dot >= 0:
                return coefficient, exact_dot, attempts
        return search(reference, nominal, dot_after, norm)

    def _commit(self, candidates, directions, coefficient):
        sizes = {}
        for c in candidates:
            target_dtype = c.parameter.dtype if c.before is None else c.before.dtype
            if c.delta.dtype != target_dtype:
                key = c.parameter.device, target_dtype
                sizes[key] = max(sizes.get(key, 0), c.delta.numel())
        buffers = {
            (device, dtype): torch.empty(size, device=device, dtype=dtype)
            for (device, dtype), size in sizes.items()
        }

        def rounded(c):
            target_dtype = c.parameter.dtype if c.before is None else c.before.dtype
            if c.delta.dtype == target_dtype:
                return c.delta
            return buffers[c.parameter.device, target_dtype][:c.delta.numel()].copy_(c.delta)

        counts = []
        for c, direction in zip(candidates, directions):
            before = c.before
            if before is None:
                flat = c.parameter.detach().view(-1)
                before = flat if c.indices is None else flat.index_select(0, c.indices)
            c.delta = self._project_weight(c, direction, coefficient)
            counts.append(torch.count_nonzero(rounded(c) != before))
        changed = int(_sum_scalars(counts))
        for c in candidates:
            self._apply(c, rounded(c), c.delta)
        return changed

    def _can_use_fused_cuda(self):
        if self._cuda_projection_unavailable:
            return False
        from ._cuda_projection import _cuda_triton_available
        device = None
        total = 0
        for group in self.param_groups:
            for p in group["params"]:
                name = self.name_of[p]
                index = self.selection[name]
                if index is not None and not index.numel():
                    continue
                if p.dtype != torch.bfloat16 or not p.is_cuda or not p.is_contiguous():
                    return False
                if device is None:
                    device = p.device
                    if not _cuda_triton_available(device):
                        return False
                elif p.device != device:
                    return False
                numel = p.numel() if index is None else index.numel()
                if numel >= 1 << 31:
                    return False
                total += numel
        return total > 0

    def _step_fused_cuda(self, selected_gradients, recycle_gradients, *, on_conflict_refresh=None):
        if recycle_gradients and type(selected_gradients) is not dict:
            raise TypeError("Recycling requires an owned dictionary of selected gradients.")
        from ._cuda_projection import RoundedDot, commit_fused_cuda, stage_fused_cuda

        candidates = []
        directions = []
        specs = []
        pending_states = []
        recycled_names = []
        device = None
        total_selected = 0

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            wd = group["weight_decay"]
            eps = group["eps"]
            amsgrad = group["amsgrad"]
            for p in group["params"]:
                name = self.name_of[p]
                index = self.selection[name]
                if index is not None:
                    if not index.numel():
                        continue
                    if index.device != p.device:
                        index = index.to(p.device)
                        self.selection[name] = index
                device = p.device
                numel = p.numel() if index is None else index.numel()
                total_selected += numel

                if recycle_gradients:
                    grad = selected_gradients.get(name)
                    if name in selected_gradients:
                        recycled_names.append(name)
                else:
                    grad = p.grad if selected_gradients is None else selected_gradients.get(name)

                existing_state = self.state.get(p)
                state = existing_state if existing_state is not None else {}
                step = state.get("step", 0) + 1
                has_state = "exp_avg" in state

                master = state.get("master_weight")
                init_master = master is None
                if init_master:
                    master = torch.empty(numel, device=device, dtype=torch.float32)

                exp_avg = state.get("exp_avg")
                exp_avg_sq = state.get("exp_avg_sq")
                max_exp_avg_sq = state.get("max_exp_avg_sq") if amsgrad else None

                has_grad = grad is not None
                if has_grad:
                    grad = grad.detach().reshape(-1)
                    if selected_gradients is None and index is not None:
                        grad = grad.index_select(0, index)
                    if grad.numel() != numel:
                        raise ValueError(f"{name}: selected gradient shape does not match the parameter coordinates.")
                    if grad.device != device or grad.dtype != torch.float32 or not grad.is_contiguous():
                        grad = grad.to(device=device, dtype=torch.float32).contiguous()
                    if not has_state:
                        exp_avg = torch.empty(numel, device=device, dtype=torch.float32)
                        exp_avg_sq = torch.empty(numel, device=device, dtype=torch.float32)
                        if amsgrad:
                            max_exp_avg_sq = torch.empty(numel, device=device, dtype=torch.float32)
                    elif amsgrad and max_exp_avg_sq is None:
                        max_exp_avg_sq = exp_avg_sq.clone()
                    if recycle_gradients:
                        delta_out = grad
                    else:
                        delta_out = torch.empty(numel, device=device, dtype=torch.float32)
                else:
                    delta_out = torch.empty(numel, device=device, dtype=torch.float32)

                safety = self._safety_direction_for(name, p, index, numel, torch.float32)
                directions.append(safety)
                new_state = dict(state, step=step, master_weight=master)
                if exp_avg is not None:
                    new_state["exp_avg"] = exp_avg
                    new_state["exp_avg_sq"] = exp_avg_sq
                    if amsgrad and max_exp_avg_sq is not None:
                        new_state["max_exp_avg_sq"] = max_exp_avg_sq
                pending_states.append((p, new_state))
                candidates.append(_Candidate(name, p, index, None, master, delta_out, new_state))
                specs.append(dict(
                    param=p, indices=index, grad=grad, delta_out=delta_out, safety=safety,
                    master=master, exp_avg=exp_avg, exp_avg_sq=exp_avg_sq,
                    max_exp_avg_sq=max_exp_avg_sq if amsgrad else None,
                    has_grad=has_grad, has_state=has_state, init_master=init_master, amsgrad=amsgrad,
                    beta1=beta1, beta2=beta2,
                    inv_bc1=1.0 / (1.0 - beta1 ** step),
                    inv_bc2=1.0 / (1.0 - beta2 ** step),
                    eps=eps, wd=wd, neg_lr=-lr, size=numel,
                ))

        staged = stage_fused_cuda(specs, device)
        if staged is None:
            self._cuda_projection_unavailable = True
            return None
        if recycle_gradients:
            for name in recycled_names:
                selected_gradients.pop(name, None)
        for p, new_state in pending_states:
            self.state[p] = new_state
        bad, dot_before, norm, dot0_val, dot0_mag, total_blocks = staged
        if bad:
            raise FloatingPointError("Nonfinite AdamW second moment or gradient.")
        if not math.isfinite(dot_before) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite AdamW direction or safety gradient.")

        conflict_refreshed = False
        if dot_before < 0 and on_conflict_refresh is not None:
            fresh = on_conflict_refresh()
            if fresh is not None:
                conflict_refreshed = True
                self.signed_safety_gradient = fresh
                self._safety_cache.clear()
                self._safety_norm_cache.clear()
                directions = [
                    self._safety_direction_for(c.name, c.parameter, c.indices, c.delta.numel(), torch.float32)
                    for c in candidates
                ]
                dots_f, norms_f = [], []
                for c, d in zip(candidates, directions):
                    p64 = d.to(torch.float64)
                    dots_f.append(torch.dot(c.delta.to(torch.float64), p64))
                    norms_f.append(torch.dot(p64, p64))
                dot_before, norm = _sum_scalars(dots_f), _sum_scalars(norms_f)
                if not math.isfinite(dot_before) or not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite refreshed safety gradient.")
                dot0_val = float("nan")
                dot0_mag = float("nan")

        nominal = -dot_before / norm if dot_before < 0 else 0.0
        coefficient = nominal
        attempts = 0
        reducer = RoundedDot.create(candidates, directions, min_elements=1)
        roundoff0 = max(64, 4 * total_blocks) * torch.finfo(torch.float64).eps

        if coefficient == 0.0:
            if math.isfinite(dot0_val) and math.isfinite(dot0_mag):
                if dot0_mag == 0.0:
                    dot_after = 0.0
                elif dot0_val > roundoff0 * dot0_mag:
                    dot_after = dot0_val
                elif dot0_val < -roundoff0 * dot0_mag:
                    dot_after = dot0_val
                else:
                    dot_after = self._evaluate(candidates, directions, 0.0)
            else:
                dot_after = self._evaluate(candidates, directions, 0.0)
        else:
            fmax = torch.finfo(torch.float32).max
            dot_after = None
            if reducer is not None and not reducer.unavailable and nominal <= fmax:
                res0 = reducer.evaluate_many_sep([nominal], stride=1)
                if res0 is not None:
                    c0_dot = reducer.certify_sep(*res0[0])
                    if c0_dot is None:
                        c0_dot = self._evaluate(candidates, directions, nominal)
                    dot_after = c0_dot
            if dot_after is None:
                dot_after = self._evaluate(candidates, directions, coefficient)

        if not math.isfinite(dot_after):
            raise FloatingPointError("Nonfinite SafeAdamW update.")
        if dot_after < 0:
            coefficient, dot_after, extra_attempts = self._repair(
                candidates, directions, nominal, dot_after, norm, dot_before, reducer=reducer,
            )
            attempts += extra_attempts
        if not math.isfinite(dot_after) or dot_after < 0:
            raise FloatingPointError("The rounded SafeAdamW update is not feasible.")

        if coefficient <= torch.finfo(torch.float32).max:
            changed = commit_fused_cuda(candidates, directions, coefficient, device)
        else:
            changed = None
        if changed is None:
            changed = self._commit(candidates, directions, coefficient)

        self.last_diagnostics = dict(
            projected=coefficient > 0, dot_before=dot_before, dot_after=dot_after,
            nominal_euclidean_coefficient=nominal, coefficient=coefficient,
            rounding_projection_attempts=attempts, selected_coordinates=total_selected,
            changed_coordinates=changed, conflict_refreshed=conflict_refreshed,
        )
        return True

    @torch.no_grad()
    def step(self, closure=None, *, selected_gradients=None, recycle_gradients=False,
             on_conflict_refresh=None):
        """Project the optimizer update, optionally reusing owned task-gradient buffers."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._can_use_fused_cuda():
            ok = self._step_fused_cuda(
                selected_gradients, recycle_gradients, on_conflict_refresh=on_conflict_refresh,
            )
            if ok is not None:
                return loss
        candidates = list(self._candidates(
            selected_gradients, include_inactive=True, recycle_gradients=recycle_gradients,
        ))
        directions = [self._safety_direction(c) for c in candidates]
        invalid = [(~torch.isfinite(c.state["exp_avg_sq"]).all()).to(torch.int64)
                   for c in candidates if "exp_avg_sq" in c.state]
        if _sum_scalars(invalid):
            raise FloatingPointError("Nonfinite AdamW second moment.")
        dots, norms = [], []
        for c, direction in zip(candidates, directions):
            precise = direction.to(torch.float64)
            dots.append(torch.dot(c.delta.to(torch.float64), precise))
            norms.append(self._safety_norm(c.name, direction, precise))
        dot_before, norm = _sum_scalars(dots), _sum_scalars(norms)
        if not math.isfinite(dot_before) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite AdamW direction or safety gradient.")
        conflict_refreshed = False
        if dot_before < 0 and on_conflict_refresh is not None:
            fresh = on_conflict_refresh()
            if fresh is not None:
                conflict_refreshed = True
                self.signed_safety_gradient = fresh
                self._safety_cache.clear()
                self._safety_norm_cache.clear()
                directions = [self._safety_direction(c) for c in candidates]
                dots, norms = [], []
                for c, direction in zip(candidates, directions):
                    precise = direction.to(torch.float64)
                    dots.append(torch.dot(c.delta.to(torch.float64), precise))
                    norms.append(self._safety_norm(c.name, direction, precise))
                dot_before, norm = _sum_scalars(dots), _sum_scalars(norms)
                if not math.isfinite(dot_before) or not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite refreshed safety gradient.")
        nominal = -dot_before / norm if dot_before < 0 else 0.0
        coefficient = nominal
        dot_after = self._evaluate(candidates, directions, coefficient)
        if not math.isfinite(dot_after):
            raise FloatingPointError("Nonfinite SafeAdamW update.")
        attempts = 0
        if dot_after < 0:
            coefficient, dot_after, attempts = self._repair(candidates, directions, nominal, dot_after, norm, dot_before)
        if not math.isfinite(dot_after) or dot_after < 0:
            raise FloatingPointError("The rounded SafeAdamW update is not feasible.")
        changed = self._commit(candidates, directions, coefficient)
        self.last_diagnostics = dict(
            projected=coefficient > 0, dot_before=dot_before, dot_after=dot_after,
            nominal_euclidean_coefficient=nominal, coefficient=coefficient,
            rounding_projection_attempts=attempts, selected_coordinates=sum(c.before.numel() for c in candidates),
            changed_coordinates=changed, conflict_refreshed=conflict_refreshed,
        )
        return loss
