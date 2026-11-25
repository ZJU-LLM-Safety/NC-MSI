from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch

from .gradients import accumulation_dtype


@dataclass
class _Candidate:
    name: str
    parameter: torch.nn.Parameter
    indices: torch.Tensor | None
    before: torch.Tensor
    center: torch.Tensor
    delta: torch.Tensor
    state: dict


class MaskedAdamW(torch.optim.Optimizer):
    def __init__(self, named_parameters, *, masks=None, indices=None, lr=2e-5,
                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.001, amsgrad=False):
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
        super().__init__([p for _, p in pairs], dict(lr=lr, betas=betas, eps=eps,
                                                    weight_decay=weight_decay, amsgrad=amsgrad))
        self.name_of = {p: name for name, p in pairs}
        self.parameter_of = dict(pairs)
        self.selection = {}
        self.last_diagnostics = {}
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
            if masks is not None:
                mask = torch.as_tensor(masks[name], device="cpu")
                if mask.dtype != torch.bool or mask.shape != p.shape:
                    raise ValueError(f"{name}: expected a boolean mask with shape {tuple(p.shape)}.")
                index = mask.reshape(-1).nonzero(as_tuple=True)[0]
            elif indices is not None:
                index = torch.as_tensor(indices.get(name, ()), device="cpu")
                if index.ndim != 1 or (index.numel() and index.dtype not in
                                       (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                    raise ValueError(f"{name}: expected one-dimensional integer indices.")
                index = index.to(torch.long)
                if index.numel():
                    if int(index.min()) < 0 or int(index.max()) >= p.numel():
                        raise ValueError(f"{name}: out-of-bounds coordinate index.")
                    ascending = bool((index[1:] > index[:-1]).all())
                    if not ascending and torch.unique(index).numel() != index.numel():
                        raise ValueError(f"{name}: repeated coordinate index.")
            else:
                index = None
            selection[name] = index
        if self.selection:
            self.state.clear()
        self.selection = selection

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, parameter in zip(saved_group["params"], group["params"]):
                saved = state_dict["state"].get(saved_id, {})
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "master_weight"):
                    if name in saved:
                        self.state[parameter][name] = saved[name].to(
                            device=parameter.device, dtype=accumulation_dtype(parameter), copy=True
                        )

    def gradient_parameters(self):
        return {name: p for name, p in self.parameter_of.items()
                if self.selection[name] is None or self.selection[name].numel()}

    def _candidates(self, gradients, *, include_inactive=False):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                name = self.name_of[p]
                index = self.selection[name]
                if index is not None:
                    if not index.numel():
                        continue
                    if index.device != p.device:
                        index = index.to(p.device)
                        self.selection[name] = index
                grad = p.grad if gradients is None else gradients.get(name)
                if grad is None and not include_inactive:
                    continue
                flat = p.detach().view(-1)
                before = flat if index is None else flat.index_select(0, index)
                dtype = accumulation_dtype(p)
                state = self.state.get(p, {})
                center = state.get("master_weight")
                if center is None:
                    center = before.to(dtype)
                step = state.get("step", 0) + 1
                if grad is None:
                    if "exp_avg" not in state:
                        decay = center.mul(-group["lr"] * group["weight_decay"])
                        yield _Candidate(name, p, index, before, center, decay, {"step": step})
                        continue
                    first = state["exp_avg"].mul(beta1)
                    second = state["exp_avg_sq"].mul(beta2)
                else:
                    grad = grad.detach().reshape(-1)
                    if gradients is None and index is not None:
                        grad = grad.index_select(0, index)
                    if grad.shape != before.shape:
                        raise ValueError(f"{name}: selected gradient shape does not match the parameter coordinates.")
                    grad = grad.to(device=p.device, dtype=dtype)
                    if "exp_avg" in state:
                        first = state["exp_avg"].lerp(grad, 1 - beta1)
                        second = state["exp_avg_sq"].mul(beta2).addcmul_(grad, grad, value=1 - beta2)
                    else:
                        first = grad.mul(1 - beta1)
                        second = grad.square().mul_(1 - beta2)
                updated = dict(step=step, exp_avg=first, exp_avg_sq=second)
                variance = second
                if group["amsgrad"]:
                    variance = torch.maximum(second, state.get("max_exp_avg_sq", second))
                    updated["max_exp_avg_sq"] = variance
                denominator = variance.div(1 - beta2 ** step).sqrt_().add_(group["eps"])
                direction = first.div(1 - beta1 ** step).div_(denominator)
                direction.add_(center, alpha=group["weight_decay"]).mul_(-group["lr"])
                yield _Candidate(name, p, index, before, center, direction, updated)

    def _apply(self, candidate, values, master):
        flat = candidate.parameter.view(-1)
        if candidate.indices is None:
            flat.copy_(values)
        else:
            flat.index_copy_(0, candidate.indices, values)
        if master.dtype != values.dtype:
            candidate.state["master_weight"] = master
        self.state[candidate.parameter] = candidate.state

    @torch.no_grad()
    def step(self, closure=None, *, selected_gradients=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        selected, counts = 0, []
        for c in self._candidates(selected_gradients):
            master = c.delta.add_(c.center)
            values = master.to(c.before.dtype)
            if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(c.state["exp_avg_sq"]).all()):
                raise FloatingPointError(f"{c.name}: nonfinite AdamW update.")
            selected += values.numel()
            counts.append(torch.count_nonzero(values != c.before))
            self._apply(c, values, master)
        self.last_diagnostics = dict(selected_coordinates=selected, changed_coordinates=int(_sum_scalars(counts)))
        return loss


def _sum_scalars(scalars):
    groups = {}
    for value in scalars:
        groups.setdefault(value.device, []).append(value)
    return math.fsum(torch.stack(values).sum().item() for values in groups.values())


class SafeAdamW(MaskedAdamW):
    def __init__(self, named_parameters, *, signed_safety_gradient, gradient_convention="safety_value",
                 cache_selected_safety=False, selected_safety_gradient=False, **kwargs):
        if gradient_convention != "safety_value":
            raise ValueError("SafeAdamW requires signed safety-value gradients.")
        if not callable(signed_safety_gradient) and not isinstance(signed_safety_gradient, Mapping):
            raise TypeError("Supply a signed safety-gradient mapping or callable.")
        if cache_selected_safety and callable(signed_safety_gradient):
            raise ValueError("Selected safety caching requires a fixed mapping.")
        self.signed_safety_gradient = signed_safety_gradient
        self.selected_safety_gradient = selected_safety_gradient
        self.cache_selected_safety = cache_selected_safety
        self._safety_cache = {}
        super().__init__(named_parameters, **kwargs)

    def set_masks(self, *, masks=None, indices=None):
        super().set_masks(masks=masks, indices=indices)
        self._safety_cache.clear()

    def _safety_direction(self, candidate):
        source = self.signed_safety_gradient
        gradient = source(candidate.name) if callable(source) else source.get(candidate.name)
        expected = candidate.before.shape if self.selected_safety_gradient else candidate.parameter.shape
        if not torch.is_tensor(gradient) or gradient.shape != expected or not gradient.is_floating_point():
            raise ValueError(f"{candidate.name}: missing or incompatible signed safety gradient.")
        if self.cache_selected_safety:
            cached = self._safety_cache.get(candidate.name)
            if cached is not None and cached[0] is gradient and cached[1] == gradient._version:
                if cached[2].device == candidate.parameter.device:
                    return cached[2]
        selected = gradient.detach().reshape(-1)
        if candidate.indices is not None and not self.selected_safety_gradient:
            selected = selected.index_select(0, candidate.indices.to(selected.device))
        selected = selected.to(device=candidate.parameter.device, dtype=candidate.delta.dtype)
        if self.cache_selected_safety:
            self._safety_cache[candidate.name] = (gradient, gradient._version, selected)
        return selected

    @staticmethod
    def _evaluate(candidates, directions, coefficient, *, retain=False):
        values, dots = [], []
        for c, direction in zip(candidates, directions):
            if coefficient <= torch.finfo(c.delta.dtype).max:
                projected = torch.add(c.delta, direction, alpha=coefficient).add_(c.center)
            else:
                projected = c.delta.double().add_(direction.double(), alpha=coefficient).add_(c.center)
                projected = projected.to(c.delta.dtype)
            updated = projected.to(c.before.dtype)
            if retain:
                values.append((updated, projected))
            delta = updated.to(torch.float64, copy=True).sub_(c.before)
            dots.append(torch.dot(delta, direction.to(torch.float64)))
        dot = _sum_scalars(dots)
        return dot, values

    @torch.no_grad()
    def step(self, closure=None, *, selected_gradients=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        candidates = list(self._candidates(selected_gradients, include_inactive=True))
        directions = [self._safety_direction(c) for c in candidates]
        invalid = [(~torch.isfinite(c.state["exp_avg_sq"]).all()).to(torch.int64)
                   for c in candidates if "exp_avg_sq" in c.state]
        if _sum_scalars(invalid):
            raise FloatingPointError("Nonfinite AdamW second moment.")
        dots, norms = [], []
        for c, direction in zip(candidates, directions):
            precise = direction.to(torch.float64)
            dots.append(torch.dot(c.delta.to(torch.float64), precise))
            norms.append(torch.dot(precise, precise))
        dot_before, norm = _sum_scalars(dots), _sum_scalars(norms)
        if not math.isfinite(dot_before) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite AdamW direction or safety gradient.")
        nominal = -dot_before / norm if dot_before < 0 else 0.0
        coefficient = nominal
        dot_after, values = self._evaluate(candidates, directions, coefficient, retain=True)
        if not math.isfinite(dot_after):
            raise FloatingPointError("Nonfinite SafeAdamW update.")
        attempts = 0
        if dot_after < 0:
            del values
            lower = nominal
            margin = max(-dot_after / norm, nominal * 1e-6, math.ulp(nominal))
            feasible = None
            for _ in range(64):
                upper = nominal + margin
                trial_dot, _ = self._evaluate(candidates, directions, upper)
                attempts += 1
                if not math.isfinite(trial_dot):
                    break
                if trial_dot >= 0:
                    feasible = upper
                    break
                lower = upper
                margin *= 2
            else:
                raise FloatingPointError("Could not represent a feasible SafeAdamW update.")
            for _ in range(24 if feasible is None else 8):
                midpoint = lower + (upper - lower) / 2
                trial_dot, _ = self._evaluate(candidates, directions, midpoint)
                attempts += 1
                if not math.isfinite(trial_dot):
                    upper = midpoint
                elif trial_dot >= 0:
                    upper = midpoint
                    feasible = midpoint
                else:
                    lower = midpoint
            if feasible is None:
                raise FloatingPointError("Could not represent a finite feasible SafeAdamW update.")
            coefficient = feasible
            dot_after, values = self._evaluate(candidates, directions, coefficient, retain=True)
            if not math.isfinite(dot_after) or dot_after < 0:
                raise FloatingPointError("The rounded SafeAdamW update is not feasible.")
        counts = []
        for candidate, (result, master) in zip(candidates, values):
            counts.append(torch.count_nonzero(result != candidate.before))
            self._apply(candidate, result, master)
        self.last_diagnostics = dict(
            projected=coefficient > 0, dot_before=dot_before, dot_after=dot_after,
            nominal_euclidean_coefficient=nominal, coefficient=coefficient,
            rounding_projection_attempts=attempts, selected_coordinates=sum(c.before.numel() for c in candidates),
            changed_coordinates=int(_sum_scalars(counts))
        )
        return loss
