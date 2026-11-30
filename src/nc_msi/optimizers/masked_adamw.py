from dataclasses import dataclass
import math

import torch

from ..runtime.gradients import accumulation_dtype, scatter_flat_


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
            index_dtype = torch.int32 if p.numel() <= (1 << 31) - 1 else torch.int64
            if masks is not None:
                mask = torch.as_tensor(masks[name], device="cpu")
                if mask.dtype != torch.bool or mask.shape != p.shape:
                    raise ValueError(f"{name}: expected a boolean mask with shape {tuple(p.shape)}.")
                index = mask.reshape(-1).nonzero(as_tuple=True)[0].to(index_dtype)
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
                    index = check.to(index_dtype)
                else:
                    index = index.to(index_dtype)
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

    def _candidates(self, gradients, *, include_inactive=False, recycle_gradients=False):
        if recycle_gradients and type(gradients) is not dict:
            raise TypeError("Recycling requires an owned dictionary of selected gradients.")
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
                if recycle_gradients:
                    grad = gradients.pop(name, None)
                else:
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
                if recycle_gradients and grad is not None:
                    direction = torch.div(first, 1 - beta1 ** step, out=grad).div_(denominator)
                else:
                    direction = first.div(1 - beta1 ** step).div_(denominator)
                direction.add_(center, alpha=group["weight_decay"]).mul_(-group["lr"])
                yield _Candidate(name, p, index, before, center, direction, updated)

    def _apply(self, candidate, values, master):
        flat = candidate.parameter.view(-1)
        if candidate.indices is None:
            flat.copy_(values)
        else:
            scatter_flat_(flat, candidate.indices, values)
        if master.dtype != values.dtype:
            candidate.state["master_weight"] = master
        self.state[candidate.parameter] = candidate.state

    def _apply_validated(self, pending, counts):
        if not pending:
            return
        if len(pending) == 1:
            invalid = bool(pending[0][3])
        else:
            invalid = _sum_scalars(flag.to(torch.int64) for _, _, _, flag in pending)
        for candidate, values, master, flag in pending:
            if invalid and (len(pending) == 1 or bool(flag)):
                raise FloatingPointError(f"{candidate.name}: nonfinite AdamW update.")
            counts.append(torch.count_nonzero(values != candidate.before))
            self._apply(candidate, values, master)

    @torch.no_grad()
    def step(self, closure=None, *, selected_gradients=None, recycle_gradients=False):
        """Update weights. With recycling, relinquish the mapping and its tensor storage."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        selected, counts = 0, []
        pending, pending_coordinates = [], 0
        batch_coordinates = 0
        if selected_gradients is not None:
            parameters = self.parameter_of.values()
            storages = {(p.device, p.untyped_storage().data_ptr()) for p in parameters}
            if len(storages) == len(parameters):
                batch_coordinates = 1 << 20
        for c in self._candidates(selected_gradients, recycle_gradients=recycle_gradients):
            master = c.delta.add_(c.center)
            values = master.to(c.before.dtype)
            invalid = ~(torch.isfinite(values).all() & torch.isfinite(c.state["exp_avg_sq"]).all())
            if pending and (pending_coordinates + values.numel() > batch_coordinates or not values.is_cuda):
                self._apply_validated(pending, counts)
                pending, pending_coordinates = [], 0
            selected += values.numel()
            pending.append((c, values, master, invalid))
            pending_coordinates += values.numel()
            if not values.is_cuda or pending_coordinates >= batch_coordinates:
                self._apply_validated(pending, counts)
                pending, pending_coordinates = [], 0
        self._apply_validated(pending, counts)
        self.last_diagnostics = dict(selected_coordinates=selected, changed_coordinates=int(_sum_scalars(counts)))
        return loss


def _sum_scalars(scalars):
    groups = {}
    for value in scalars:
        groups.setdefault(value.device, []).append(value)
    return math.fsum(torch.stack(values).sum().item() for values in groups.values())
