from ..optimizers.safe_adamw import SafeAdamW
from .training import train_selected


def safety_preserving_adaptation(model, bottom_coordinates, samples, sample_loss, *,
                                 signed_safety_gradient=None, refresh_safety_gradient=None,
                                 selected_safety_gradient=False, steps=1000, grad_accum=4,
                                 lr=2e-5, weight_decay=0.001, warmup_ratio=0.0, seed=42,
                                 on_step=None):
    if not any(indices.numel() for indices in bottom_coordinates.values()):
        raise ValueError("SPA requires a nonempty bottom-ranked coordinate selection.")
    if (signed_safety_gradient is None) == (refresh_safety_gradient is None):
        raise ValueError("Supply either fixed signed gradients or a refresh callback.")
    optimizer = SafeAdamW(
        model.named_parameters(), indices=bottom_coordinates, lr=lr, weight_decay=weight_decay,
        signed_safety_gradient={} if signed_safety_gradient is None else signed_safety_gradient,
        selected_safety_gradient=selected_safety_gradient,
        cache_selected_safety=(signed_safety_gradient is not None and selected_safety_gradient),
    )

    def refresh(step):
        optimizer.signed_safety_gradient = refresh_safety_gradient(step)

    return train_selected(model, optimizer, samples, sample_loss, steps=steps,
                          grad_accum=grad_accum, seed=seed, warmup_ratio=warmup_ratio,
                          before_step=refresh if refresh_safety_gradient is not None else None,
                          on_step=on_step)
