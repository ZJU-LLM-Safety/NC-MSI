from collections.abc import Mapping
import math

import torch

from .masked_adamw import MaskedAdamW, _sum_scalars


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
