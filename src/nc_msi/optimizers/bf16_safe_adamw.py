from collections.abc import Mapping
import math
from subprocess import CalledProcessError

import torch

from ._triton_bf16_safeadamw import (
    CompilationError,
    triton,
    triton_bf16_available,
)
if triton is not None:
    from ._triton_bf16_safeadamw import (
        _bf16_commit_kernel,
        _bf16_multi_trial_dot_kernel,
        _bf16_safeadamw_stage_dot_kernel,
    )


class Bf16SafeAdamW(torch.optim.Optimizer):

    state_dtype = torch.bfloat16
    _block_size = 2048
    _repair_multipliers = (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0)

    def __init__(self, named_parameters, *, signed_safety_gradient, indices=None, masks=None,
                 gradient_convention="safety_value", selected_safety_gradient=False,
                 lr=2e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.001):
        if gradient_convention != "safety_value":
            raise ValueError("Bf16SafeAdamW requires signed safety-value gradients.")
        if not callable(signed_safety_gradient) and not isinstance(signed_safety_gradient, Mapping):
            raise TypeError("Supply a signed safety-gradient mapping or callable.")
        if not all(math.isfinite(x) and x >= 0 for x in (lr, weight_decay)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("lr and weight_decay must be nonnegative and eps must be positive.")
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("betas must lie in [0, 1).")

        pairs = [(name, p) for name, p in named_parameters if p.requires_grad]
        if not pairs or len({name for name, _ in pairs}) != len(pairs) or len({id(p) for _, p in pairs}) != len(pairs):
            raise ValueError("Supply unique names and trainable parameter objects.")
        for name, p in pairs:
            if not p.is_floating_point() or not p.is_contiguous() or p.is_meta:
                raise ValueError(f"{name}: expected a resident contiguous floating-point parameter.")

        super().__init__([p for _, p in pairs], dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.name_of = {p: name for name, p in pairs}
        self.parameter_of = dict(pairs)
        self.signed_safety_gradient = signed_safety_gradient
        self.selected_safety_gradient = selected_safety_gradient
        self.selection = {}
        self.last_diagnostics = {}
        self._m = {}
        self._v = {}
        self._safety_cache = {}
        self._triton_unavailable = False
        self._partials3 = {}
        self._partials8 = {}
        self._changed = {}
        self.set_masks(masks=masks, indices=indices)

    def set_masks(self, *, masks=None, indices=None):
        if masks is not None and indices is not None:
            raise ValueError("Supply masks or indices.")
        if masks is not None and set(masks) != self.parameter_of.keys():
            raise ValueError("Boolean masks must cover every trainable parameter.")
        if indices is not None and indices.keys() - self.parameter_of.keys():
            raise ValueError("Coordinate indices reference unknown trainable parameters.")
        selection = {}
        for name, p in self.parameter_of.items():
            idx_dtype = torch.int32 if p.numel() <= (1 << 31) - 1 else torch.int64
            if masks is not None:
                mask = torch.as_tensor(masks[name], device="cpu")
                if mask.dtype != torch.bool or mask.shape != p.shape:
                    raise ValueError(f"{name}: expected a boolean mask with shape {tuple(p.shape)}.")
                index = mask.reshape(-1).nonzero(as_tuple=True)[0].to(device=p.device, dtype=idx_dtype)
            elif indices is not None:
                supplied = indices.get(name, ())
                index = (supplied if torch.is_tensor(supplied) and supplied.device == p.device
                         else torch.as_tensor(supplied, device="cpu"))
                if index.ndim != 1 or (index.numel() and index.dtype not in
                                       (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                    raise ValueError(f"{name}: expected one-dimensional integer indices.")
                if index.numel():
                    check = index.to(torch.int64) if index.dtype not in (torch.int32, torch.int64) else index
                    if int(check.min()) < 0 or int(check.max()) >= p.numel():
                        raise ValueError(f"{name}: out-of-bounds coordinate index.")
                    ascending = bool((check[1:] > check[:-1]).all())
                    if not ascending and torch.unique(check).numel() != check.numel():
                        raise ValueError(f"{name}: repeated coordinate index.")
                    index = check.to(device=p.device, dtype=idx_dtype).contiguous()
                else:
                    index = index.to(device=p.device, dtype=idx_dtype).contiguous()
            else:
                index = None
            selection[name] = index
        self.selection = selection
        self._m.clear()
        self._v.clear()
        self._safety_cache.clear()
        self._partials3.clear()
        self._partials8.clear()
        self._changed.clear()

    def gradient_parameters(self):
        return {name: p for name, p in self.parameter_of.items()
                if self.selection[name] is None or self.selection[name].numel()}

    def _safety_direction_for(self, name, parameter, index, numel):
        source = self.signed_safety_gradient
        gradient = source(name) if callable(source) else source.get(name)
        if gradient is None:
            return None
        expected = (numel,) if self.selected_safety_gradient else parameter.shape
        if not torch.is_tensor(gradient) or gradient.shape != expected or not gradient.is_floating_point():
            raise ValueError(f"{name}: incompatible signed safety gradient.")
        cached = self._safety_cache.get(name)
        if (not callable(source) and cached is not None
                and cached[0] is gradient and cached[1] == gradient._version
                and cached[2].device == parameter.device):
            return cached[2]
        selected = gradient.detach().reshape(-1)
        if index is not None and not self.selected_safety_gradient:
            selected = selected.index_select(0, index.to(selected.device))
        selected = selected.to(device=parameter.device, dtype=torch.bfloat16).contiguous()
        if not callable(source):
            self._safety_cache[name] = (gradient, gradient._version, selected)
        return selected

    def _ensure_moments(self, name, parameter, numel):
        if name not in self._m:
            self._m[name] = torch.zeros(numel, dtype=torch.bfloat16, device=parameter.device)
            self._v[name] = torch.zeros(numel, dtype=torch.bfloat16, device=parameter.device)
        return self._m[name], self._v[name]

    def _ensure_triton_buffers(self, active):
        blocks_per_dev = {}
        for item in active:
            dev = item["param"].device
            blocks_per_dev[dev] = blocks_per_dev.get(dev, 0) + triton.cdiv(item["numel"], self._block_size)
        for dev, nb in blocks_per_dev.items():
            if dev not in self._partials3 or self._partials3[dev].shape[0] < nb:
                self._partials3[dev] = torch.empty((nb, 3), dtype=torch.float64, device=dev)
                self._partials8[dev] = torch.empty((nb, 8), dtype=torch.float64, device=dev)
                self._changed[dev] = torch.empty(nb, dtype=torch.int64, device=dev)
        return blocks_per_dev

    def _can_use_triton(self, active):
        if self._triton_unavailable or not active:
            return False
        for item in active:
            p = item["param"]
            if p.dtype != torch.bfloat16 or not p.is_contiguous() or not triton_bf16_available(p.device):
                return False
            if item["numel"] >= (1 << 31):
                return False
        return True

    def _prepare_active(self, selected_gradients, recycle_gradients):
        if recycle_gradients and type(selected_gradients) is not dict:
            raise TypeError("Recycling requires an owned dictionary of selected gradients.")
        active = []
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                name = self.name_of[p]
                index = self.selection[name]
                if index is not None:
                    if not index.numel():
                        continue
                    if index.device != p.device:
                        index = index.to(p.device)
                        self.selection[name] = index
                numel = p.numel() if index is None else index.numel()
                if selected_gradients is None:
                    raw_grad = p.grad
                    if raw_grad is None:
                        continue
                    g_flat = raw_grad.detach().reshape(-1)
                    if index is not None:
                        delta_buf = g_flat.index_select(0, index).to(dtype=torch.bfloat16).contiguous()
                    elif raw_grad.dtype == torch.bfloat16 and raw_grad.is_contiguous():
                        delta_buf = g_flat
                    else:
                        delta_buf = g_flat.to(dtype=torch.bfloat16).contiguous()
                else:
                    raw_grad = selected_gradients.pop(name, None) if recycle_gradients else selected_gradients.get(name)
                    if raw_grad is None:
                        continue
                    g_flat = raw_grad.detach().reshape(-1)
                    if g_flat.numel() != numel:
                        raise ValueError(f"{name}: selected gradient shape does not match coordinates.")
                    if recycle_gradients and g_flat.device == p.device and g_flat.dtype == torch.bfloat16 and g_flat.is_contiguous():
                        delta_buf = g_flat
                    else:
                        delta_buf = g_flat.to(device=p.device, dtype=torch.bfloat16).contiguous()
                state = self.state[p]
                step = state.get("step", 0) + 1
                state["step"] = step
                m_buf, v_buf = self._ensure_moments(name, p, numel)
                safety = self._safety_direction_for(name, p, index, numel)
                active.append(dict(
                    name=name, param=p, index=index, numel=numel, delta=delta_buf,
                    m=m_buf, v=v_buf, safety=safety,
                    lr=lr, wd=wd, beta1=beta1, beta2=beta2, eps=eps,
                    inv_bc1=1.0 / (1.0 - beta1 ** step), inv_bc2=1.0 / (1.0 - beta2 ** step),
                    clear_param_grad=(selected_gradients is None),
                ))
        return active

    def _eval_realized_dot_torch(self, active, coeff):
        total = 0.0
        for item in active:
            s = item["safety"]
            if s is None:
                continue
            p_flat = item["param"].detach().view(-1)
            p_old = p_flat if item["index"] is None else p_flat.index_select(0, item["index"])
            pf = p_old.float()
            sf = s.float()
            upd = pf + item["delta"].float()
            if coeff != 0.0:
                upd = upd + sf * coeff
            w_new = upd.to(p_old.dtype)
            total += float(torch.dot((w_new.float() - pf).double(), sf.double()).item())
        return total

    def _repair_fallback(self, active, base_coeff, start_mult):
        lower = base_coeff * start_mult
        upper = lower * 2.0
        dot_u = self._eval_realized_dot_torch(active, upper)
        for _ in range(32):
            if dot_u >= 0.0:
                return upper, dot_u
            lower = upper
            upper *= 2.0
            if not math.isfinite(upper):
                raise FloatingPointError("Could not represent a feasible Bf16SafeAdamW update.")
            dot_u = self._eval_realized_dot_torch(active, upper)
        raise FloatingPointError("Could not represent a feasible Bf16SafeAdamW update.")

    def _step_triton(self, active, on_conflict_refresh):
        block = self._block_size
        blocks_per_dev = self._ensure_triton_buffers(active)
        dev_offsets = {dev: 0 for dev in blocks_per_dev}
        try:
            for item in active:
                p = item["param"]
                dev = p.device
                n = item["numel"]
                nb = triton.cdiv(n, block)
                has_idx = item["index"] is not None
                has_s = item["safety"] is not None
                start_blk = dev_offsets[dev]
                if has_s:
                    dev_offsets[dev] += nb
                p_flat = p.detach().view(-1)
                idx_ptr = item["index"] if has_idx else p_flat
                gs_ptr = item["safety"] if has_s else p_flat
                with torch.cuda.device(dev):
                    _bf16_safeadamw_stage_dot_kernel[(nb,)](
                        p_flat, idx_ptr, item["delta"], item["m"], item["v"],
                        gs_ptr, self._partials3[dev].view(-1), n, start_blk,
                        item["lr"], item["wd"], item["beta1"], item["beta2"],
                        1.0 - item["beta1"], 1.0 - item["beta2"],
                        item["inv_bc1"], item["inv_bc2"], item["eps"],
                        HAS_INDEX=has_idx, HAS_SAFETY=has_s, BLOCK_SIZE=block,
                    )
        except (CalledProcessError, CompilationError, OSError):
            self._triton_unavailable = True
            return None

        dot_nom, dot_real, norm_sq = 0.0, 0.0, 0.0
        for dev, used in dev_offsets.items():
            if used > 0:
                s = self._partials3[dev][:used].sum(dim=0).tolist()
                dot_nom += s[0]
                dot_real += s[1]
                norm_sq += s[2]

        conflict_refreshed = False
        if (dot_nom < 0.0 or dot_real < 0.0) and on_conflict_refresh is not None:
            fresh = on_conflict_refresh()
            if fresh is not None:
                conflict_refreshed = True
                self.signed_safety_gradient = fresh
                self._safety_cache.clear()
                dot_nom, dot_real, norm_sq = 0.0, 0.0, 0.0
                for item in active:
                    item["safety"] = self._safety_direction_for(
                        item["name"], item["param"], item["index"], item["numel"],
                    )
                    if item["safety"] is None:
                        continue
                    p_flat = item["param"].detach().view(-1)
                    p_old = p_flat if item["index"] is None else p_flat.index_select(0, item["index"])
                    pf = p_old.float()
                    sf64 = item["safety"].float().double()
                    df = item["delta"].float()
                    w_cand = (pf + df).to(p_old.dtype)
                    dot_nom += float(torch.dot(df.double(), sf64).item())
                    dot_real += float(torch.dot((w_cand.float() - pf).double(), sf64).item())
                    norm_sq += float(torch.dot(sf64, sf64).item())

        coeff = 0.0
        dot_after = dot_real
        repair_attempts = 0
        if dot_real < 0.0 and norm_sq > 0.0:
            repair_attempts = 1
            base_coeff = max(-dot_nom / norm_sq, -dot_real / norm_sq)
            mults = self._repair_multipliers
            trials_by_dev = {
                dev: torch.tensor([base_coeff * m for m in mults], dtype=torch.float32, device=dev)
                for dev in blocks_per_dev
            }
            dev_offsets = {dev: 0 for dev in blocks_per_dev}
            for item in active:
                if item["safety"] is None:
                    continue
                p = item["param"]
                dev = p.device
                n = item["numel"]
                nb = triton.cdiv(n, block)
                has_idx = item["index"] is not None
                start_blk = dev_offsets[dev]
                dev_offsets[dev] += nb
                p_flat = p.detach().view(-1)
                idx_ptr = item["index"] if has_idx else p_flat
                with torch.cuda.device(dev):
                    _bf16_multi_trial_dot_kernel[(nb,)](
                        p_flat, idx_ptr, item["delta"], item["safety"], trials_by_dev[dev],
                        self._partials8[dev].view(-1), n, start_blk,
                        HAS_INDEX=has_idx, NUM_TRIALS=8, BLOCK_SIZE=block,
                    )
            totals = [0.0] * 8
            for dev, used in dev_offsets.items():
                if used > 0:
                    vals = self._partials8[dev][:used].sum(dim=0).tolist()
                    for j in range(8):
                        totals[j] += vals[j]
            chosen = next((j for j, val in enumerate(totals) if val >= 0.0), None)
            if chosen is not None:
                coeff = base_coeff * mults[chosen]
                dot_after = totals[chosen]
            else:
                coeff, dot_after = self._repair_fallback(active, base_coeff, mults[-1])
                repair_attempts += 1

        has_proj = coeff != 0.0
        dev_offsets = {dev: 0 for dev in blocks_per_dev}
        for item in active:
            p = item["param"]
            dev = p.device
            n = item["numel"]
            nb = triton.cdiv(n, block)
            has_idx = item["index"] is not None
            use_proj = has_proj and (item["safety"] is not None)
            start_blk = dev_offsets[dev]
            dev_offsets[dev] += nb
            p_flat = p.detach().view(-1)
            idx_ptr = item["index"] if has_idx else p_flat
            gs_ptr = item["safety"] if use_proj else p_flat
            with torch.cuda.device(dev):
                _bf16_commit_kernel[(nb,)](
                    p_flat, idx_ptr, item["delta"], gs_ptr, self._changed[dev],
                    float(coeff), n, start_blk,
                    HAS_INDEX=has_idx, HAS_PROJ=use_proj, BLOCK_SIZE=block,
                )
            if item["clear_param_grad"]:
                p.grad = None

        changed = sum(int(self._changed[dev][:used].sum().item()) for dev, used in dev_offsets.items() if used > 0)
        selected = sum(item["numel"] for item in active)
        self.last_diagnostics = dict(
            projected=coeff > 0.0,
            dot_before=dot_real,
            dot_after=dot_after,
            nominal_euclidean_coefficient=(-dot_nom / norm_sq if dot_nom < 0.0 and norm_sq > 0.0 else 0.0),
            coefficient=coeff,
            rounding_projection_attempts=repair_attempts,
            selected_coordinates=selected,
            changed_coordinates=changed,
            conflict_refreshed=conflict_refreshed,
        )
        return True

    def _step_torch(self, active, on_conflict_refresh):
        dot_nom, dot_real, norm_sq = 0.0, 0.0, 0.0
        for item in active:
            p = item["param"]
            p_flat = p.detach().view(-1)
            p_old = p_flat if item["index"] is None else p_flat.index_select(0, item["index"])
            pf = p_old.float()
            gf = item["delta"].float()
            mf = item["m"].float().mul_(item["beta1"]).add_(gf, alpha=1.0 - item["beta1"])
            vf = item["v"].float().mul_(item["beta2"]).addcmul_(gf, gf, value=1.0 - item["beta2"])
            item["m"].copy_(mf)
            item["v"].copy_(vf)
            denom = (vf * item["inv_bc2"]).sqrt_().add_(item["eps"])
            delta = (mf * item["inv_bc1"]).div_(denom).add_(pf, alpha=item["wd"]).mul_(-item["lr"])
            item["delta"].copy_(delta)
            if item["safety"] is not None:
                w_cand = (pf + delta).to(p_old.dtype)
                sf64 = item["safety"].float().double()
                dot_nom += float(torch.dot(delta.double(), sf64).item())
                dot_real += float(torch.dot((w_cand.float() - pf).double(), sf64).item())
                norm_sq += float(torch.dot(sf64, sf64).item())

        conflict_refreshed = False
        if (dot_nom < 0.0 or dot_real < 0.0) and on_conflict_refresh is not None:
            fresh = on_conflict_refresh()
            if fresh is not None:
                conflict_refreshed = True
                self.signed_safety_gradient = fresh
                self._safety_cache.clear()
                dot_nom, dot_real, norm_sq = 0.0, 0.0, 0.0
                for item in active:
                    item["safety"] = self._safety_direction_for(
                        item["name"], item["param"], item["index"], item["numel"],
                    )
                    if item["safety"] is None:
                        continue
                    p_flat = item["param"].detach().view(-1)
                    p_old = p_flat if item["index"] is None else p_flat.index_select(0, item["index"])
                    pf = p_old.float()
                    df = item["delta"].float()
                    w_cand = (pf + df).to(p_old.dtype)
                    sf64 = item["safety"].float().double()
                    dot_nom += float(torch.dot(df.double(), sf64).item())
                    dot_real += float(torch.dot((w_cand.float() - pf).double(), sf64).item())
                    norm_sq += float(torch.dot(sf64, sf64).item())

        coeff = 0.0
        dot_after = dot_real
        repair_attempts = 0
        if dot_real < 0.0 and norm_sq > 0.0:
            base_coeff = max(-dot_nom / norm_sq, -dot_real / norm_sq)
            for mult in self._repair_multipliers:
                repair_attempts += 1
                trial = base_coeff * mult
                d_trial = self._eval_realized_dot_torch(active, trial)
                coeff, dot_after = trial, d_trial
                if d_trial >= 0.0:
                    break
            else:
                coeff, dot_after = self._repair_fallback(active, base_coeff, self._repair_multipliers[-1])
                repair_attempts += 1

        changed = 0
        for item in active:
            p = item["param"]
            p_flat = p.detach().view(-1)
            p_old = p_flat if item["index"] is None else p_flat.index_select(0, item["index"])
            upd = p_old.float().add_(item["delta"].float())
            if coeff != 0.0 and item["safety"] is not None:
                upd.add_(item["safety"].float(), alpha=coeff)
            w_new = upd.to(p_old.dtype)
            changed += int(torch.count_nonzero(w_new != p_old).item())
            if item["index"] is None:
                p_flat.copy_(w_new)
            else:
                p_flat.index_copy_(0, item["index"].to(torch.long), w_new)
            if item["clear_param_grad"]:
                p.grad = None

        selected = sum(item["numel"] for item in active)
        self.last_diagnostics = dict(
            projected=coeff > 0.0,
            dot_before=dot_real,
            dot_after=dot_after,
            nominal_euclidean_coefficient=(-dot_nom / norm_sq if dot_nom < 0.0 and norm_sq > 0.0 else 0.0),
            coefficient=coeff,
            rounding_projection_attempts=repair_attempts,
            selected_coordinates=selected,
            changed_coordinates=changed,
            conflict_refreshed=conflict_refreshed,
        )

    @torch.no_grad()
    def step(self, closure=None, *, selected_gradients=None, recycle_gradients=False,
             on_conflict_refresh=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        active = self._prepare_active(selected_gradients, recycle_gradients)
        if not active:
            self.last_diagnostics = dict(
                projected=False, dot_before=0.0, dot_after=0.0,
                nominal_euclidean_coefficient=0.0, coefficient=0.0,
                rounding_projection_attempts=0, selected_coordinates=0,
                changed_coordinates=0, conflict_refreshed=False,
            )
            return loss
        if self._can_use_triton(active):
            ok = self._step_triton(active, on_conflict_refresh)
            if ok is not None:
                return loss
        self._step_torch(active, on_conflict_refresh)
        return loss
