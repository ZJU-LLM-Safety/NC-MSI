"""Weight granularity from SafeSeek Eq. (2) and (5) for the released alignment trainer."""

from contextlib import contextmanager, nullcontext
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class WeightMaskProduct(torch.autograd.Function):
    """Rematerialize the per-weight binary mask for backward."""

    @staticmethod
    def forward(ctx, inputs, weight, logits, bias, inverse):
        ctx.save_for_backward(inputs, weight, logits)
        ctx.inverse = inverse
        mask = logits.sigmoid() > 0.5
        return F.linear(inputs, weight * (mask.logical_not_() if inverse else mask), bias)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weight, logits = ctx.saved_tensors
        probability = logits.sigmoid()
        grad_inputs = None
        if ctx.needs_input_grad[0]:
            mask = probability > 0.5
            if ctx.inverse:
                mask.logical_not_()
            grad_inputs = F.linear(grad_output, (weight * mask).T)
        flat_inputs = inputs.reshape(-1, weight.shape[1])
        flat_output = grad_output.reshape(-1, weight.shape[0])
        grad_mask = (flat_output.T @ flat_inputs).mul_(weight)
        if ctx.inverse:
            grad_mask.neg_()
        grad_logits = torch.ops.aten.sigmoid_backward(grad_mask, probability)
        return grad_inputs, None, grad_logits, None, None


class WeightMaskedLinear(nn.Module):
    use_inverse_mask = False

    def __init__(self, original):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.logits = nn.Parameter(torch.ones_like(original.weight))

    def forward(self, inputs):
        return WeightMaskProduct.apply(inputs, self.original.weight, self.logits,
                                       self.original.bias, self.use_inverse_mask)


def checkpoint_circuit_layer(function, *args, **kwargs):
    inverse = WeightMaskedLinear.use_inverse_mask

    @contextmanager
    def recompute_mask():
        previous = WeightMaskedLinear.use_inverse_mask
        WeightMaskedLinear.use_inverse_mask = inverse
        try:
            yield
        finally:
            WeightMaskedLinear.use_inverse_mask = previous

    return checkpoint(function, *args, use_reentrant=False,
                      context_fn=lambda: (nullcontext(), recompute_mask()), **kwargs)


def install_weight_masks(upstream, *, parameter_regex=None, keep_best=True):
    """Swap the masking units while keeping the released data and trainer."""
    projections = re.compile(parameter_regex or (
        r"^model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
        r"|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
    ))

    def patch_model(model):
        attention = []
        mlp = []
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear) and projections.fullmatch(f"{name}.weight"):
                parent, attribute = name.rsplit(".", 1)
                replacement = WeightMaskedLinear(module)
                setattr(model.get_submodule(parent), attribute, replacement)
                group = attention if ".self_attn." in name else mlp
                group.append(replacement.logits)
        decoder = getattr(model, "language_model", model)
        decoder.config.use_cache = False
        decoder._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=checkpoint_circuit_layer)
        return attention + mlp, attention, mlp

    def save_all_masks(model, path):
        if not keep_best and str(path).endswith("/best_safety_masks.pt"):
            return
        torch.save({f"{name}.weight": module.logits.detach().cpu()
                    for name, module in model.named_modules()
                    if isinstance(module, WeightMaskedLinear)}, path)

    upstream.AblatedLinear = WeightMaskedLinear
    upstream.patch_model = patch_model
    upstream.save_all_masks = save_all_masks
