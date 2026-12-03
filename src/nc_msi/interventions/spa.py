import random

import torch

from ..optimizers.bf16_safe_adamw import Bf16SafeAdamW
from ..optimizers.safe_adamw import SafeAdamW
from ..runtime.gradients import accumulation_dtype, collect_gradients
from .training import train_selected


def ce_safety_gradient(parameters, indices, rows, sample_loss, *, batch_size, seed, step):
    if not 1 <= batch_size <= len(rows):
        raise ValueError("The safety batch size must be between 1 and the safety pool size.")
    batch = random.Random(seed + step).sample(rows, batch_size)
    active = {name: parameters[name] for name, coordinates in indices.items()
              if coordinates is not None and coordinates.numel()}
    if not active:
        raise ValueError("A safety CE update requires at least one selected coordinate.")
    gradients = {}
    losses = []
    with collect_gradients(active, gradients, indices=indices) as backward:
        for row in batch:
            loss = sample_loss(row)
            if loss.ndim:
                raise ValueError("A safety sample loss must be scalar.")
            backward(-loss / batch_size)
            losses.append(loss.detach())
    if not bool(torch.stack(losses).isfinite().all()):
        raise FloatingPointError("The safety CE loss must be finite.")
    for name, parameter in active.items():
        if name not in gradients:
            gradients[name] = torch.zeros(indices[name].numel(), device=parameter.device,
                                          dtype=accumulation_dtype(parameter))
    return gradients


def _blend_safety_gradients(existing, fresh, ema_decay):
    if ema_decay <= 0.0 or not existing:
        return fresh
    blended = {}
    alpha = float(ema_decay)
    one_minus = 1.0 - alpha
    for name, g_new in fresh.items():
        g_old = existing.get(name)
        if g_old is not None and g_old.shape == g_new.shape:
            g_old = g_old.to(device=g_new.device, dtype=g_new.dtype)
            g_old.mul_(alpha).add_(g_new, alpha=one_minus)
            blended[name] = g_old
        else:
            blended[name] = g_new
    return blended


def safety_preserving_adaptation(model, bottom_coordinates, samples, sample_loss, *,
                                 signed_safety_gradient=None, refresh_safety_gradient=None,
                                 selected_safety_gradient=False, bounded_rounding_repair=False,
                                 state_dtype="fp32", steps=1000, grad_accum=4,
                                 lr=2e-5, weight_decay=0.001, warmup_ratio=0.0, seed=42,
                                 safety_refresh_interval=1, safety_ema_decay=0.0,
                                 adaptive_refresh_max_age=0, on_initial_refresh_done=None,
                                 on_step=None):
    if not any(indices.numel() for indices in bottom_coordinates.values()):
        raise ValueError("SPA requires a nonempty bottom-ranked coordinate selection.")
    if (signed_safety_gradient is None) == (refresh_safety_gradient is None):
        raise ValueError("Supply either fixed signed gradients or a refresh callback.")
    if state_dtype not in ("fp32", "bf16"):
        raise ValueError("state_dtype must be 'fp32' or 'bf16'.")
    if type(safety_refresh_interval) is not int or safety_refresh_interval < 0:
        raise ValueError("Use a nonnegative safety-gradient refresh interval.")
    if not (0.0 <= safety_ema_decay < 1.0):
        raise ValueError("Use a safety EMA decay in [0, 1).")
    if type(adaptive_refresh_max_age) is not int or adaptive_refresh_max_age < 0:
        raise ValueError("Use a nonnegative adaptive refresh max age.")
    if signed_safety_gradient is not None and (safety_refresh_interval not in (0, 1) or adaptive_refresh_max_age != 0):
        raise ValueError("A refresh interval or adaptive refresh requires a safety-gradient callback.")

    init_grad = {} if signed_safety_gradient is None else signed_safety_gradient
    if state_dtype == "bf16":
        optimizer = Bf16SafeAdamW(
            model.named_parameters(), indices=bottom_coordinates, lr=lr, weight_decay=weight_decay,
            signed_safety_gradient=init_grad,
            selected_safety_gradient=selected_safety_gradient,
        )
    else:
        optimizer = SafeAdamW(
            model.named_parameters(), indices=bottom_coordinates, lr=lr, weight_decay=weight_decay,
            signed_safety_gradient=init_grad,
            selected_safety_gradient=selected_safety_gradient,
            bounded_rounding_repair=bounded_rounding_repair,
            cache_selected_safety=(signed_safety_gradient is not None and selected_safety_gradient),
        )

    last_refresh = 0 if signed_safety_gradient is not None else None

    def do_refresh(step):
        nonlocal last_refresh
        existing = optimizer.signed_safety_gradient if safety_ema_decay > 0.0 else None
        if safety_ema_decay <= 0.0:
            optimizer.signed_safety_gradient = {}
        fresh = refresh_safety_gradient(step)
        blended = _blend_safety_gradients(existing, fresh, safety_ema_decay)
        optimizer.signed_safety_gradient = blended
        last_refresh = step
        return blended

    def refresh(step):
        if adaptive_refresh_max_age > 0:
            if last_refresh is None or (step - last_refresh) >= adaptive_refresh_max_age:
                do_refresh(step)
        elif step == 0 or (safety_refresh_interval and step % safety_refresh_interval == 0):
            do_refresh(step)
            if step == 0 and safety_refresh_interval == 0 and on_initial_refresh_done is not None:
                on_initial_refresh_done()

    def conflict_refresh_factory(step):
        if adaptive_refresh_max_age <= 0 or refresh_safety_gradient is None:
            return None

        def on_conflict():
            if last_refresh is not None and step > last_refresh:
                return do_refresh(step)
            return None

        return on_conflict

    def report(row):
        age = None if last_refresh is None else row["step"] - 1 - last_refresh
        on_step({**row, "safety_gradient_age": age})

    return train_selected(model, optimizer, samples, sample_loss, steps=steps,
                          grad_accum=grad_accum, seed=seed, warmup_ratio=warmup_ratio,
                          before_step=refresh if refresh_safety_gradient is not None else None,
                          on_step=report if on_step is not None else None,
                          conflict_refresh_factory=conflict_refresh_factory if adaptive_refresh_max_age > 0 else None)
