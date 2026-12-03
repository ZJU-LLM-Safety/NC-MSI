import math
import random

import torch

from ..runtime.gradients import collect_gradients
from ..identification.policy_gradient import response_log_probability


def assistant_nll(response_logits, response_ids):
    return -response_log_probability(response_logits, response_ids).mean() / response_ids.shape[1]


def train_selected(model, optimizer, samples, sample_loss, *, steps, grad_accum, seed,
                   warmup_ratio, before_step=None, on_step=None, conflict_refresh_factory=None):
    if steps < 1 or grad_accum < 1 or not 0 <= warmup_ratio <= 1:
        raise ValueError("Use positive training counts and a warmup ratio in [0, 1].")
    rows = list(samples)
    if len(rows) < steps * grad_accum:
        raise ValueError(f"Training needs at least {steps * grad_accum} samples.")
    rows = rows[:steps * grad_accum]
    random.Random(seed).shuffle(rows)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    warmup_steps = math.ceil(steps * warmup_ratio)
    parameters = optimizer.gradient_parameters()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        for step in range(steps):
            if before_step is not None:
                before_step(step)
            factor = 1.0
            if warmup_steps:
                if step < warmup_steps:
                    factor = step / warmup_steps
                else:
                    progress = (step - warmup_steps) / max(1, steps - warmup_steps)
                    factor = 0.5 * (1 + math.cos(math.pi * progress))
            for group, base_rate in zip(optimizer.param_groups, base_rates):
                group["lr"] = base_rate * factor

            gradients = {}
            losses = []
            grad_dtype = getattr(optimizer, "state_dtype", None)
            with collect_gradients(parameters, gradients, indices=optimizer.selection, dtype=grad_dtype) as backward:
                for row in rows[step * grad_accum:(step + 1) * grad_accum]:
                    loss = sample_loss(row)
                    if loss.ndim:
                        raise ValueError("The training loss must be a scalar.")
                    backward(loss / grad_accum)
                    losses.append(loss.detach())
            mean = float(torch.stack(losses).mean())
            if not math.isfinite(mean):
                raise FloatingPointError("The training loss must be finite.")
            step_kwargs = dict(selected_gradients=gradients, recycle_gradients=True)
            if conflict_refresh_factory is not None:
                step_kwargs["on_conflict_refresh"] = conflict_refresh_factory(step)
            optimizer.step(**step_kwargs)
            if on_step is not None:
                on_step({"step": step + 1, "loss": mean,
                         "learning_rate": optimizer.param_groups[0]["lr"],
                         **optimizer.last_diagnostics})
    finally:
        optimizer.zero_grad(set_to_none=True)
    return optimizer
