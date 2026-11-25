from ..optimizers.masked_adamw import MaskedAdamW
from .training import train_selected


def safety_enhancement_tuning(model, top_coordinates, samples, sample_loss, *,
                              steps=100, grad_accum=8, lr=2e-5, weight_decay=0.001,
                              warmup_ratio=0.0, seed=42, on_step=None):
    if not any(indices.numel() for indices in top_coordinates.values()):
        raise ValueError("SET requires a nonempty top-ranked coordinate selection.")
    optimizer = MaskedAdamW(model.named_parameters(), indices=top_coordinates,
                            lr=lr, weight_decay=weight_decay)
    return train_selected(model, optimizer, samples, sample_loss, steps=steps,
                          grad_accum=grad_accum, seed=seed, warmup_ratio=warmup_ratio,
                          on_step=on_step)
