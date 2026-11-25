from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch

from ..runtime.gradients import accumulation_dtype, collect_gradients


_CHUNK_SIZE = 1 << 20


@dataclass(frozen=True)
class NCMSIResult:
    scores: dict[str, torch.Tensor]
    signed_mean_gradient: dict[str, torch.Tensor]
    tensor_stds: dict[str, float]


def matrix_parameters(model, include=None):
    return {
        name: param
        for name, param in model.named_parameters()
        if param.requires_grad and param.is_floating_point() and param.ndim >= 2
        and param.numel() >= 2 and (include is None or include.search(name))
    }


def _weight_std(parameter):
    dtype = accumulation_dtype(parameter)
    flat = parameter.detach().reshape(-1)
    if flat.dtype == dtype or flat.numel() <= _CHUNK_SIZE:
        return flat.to(dtype).std()
    variances, means, counts = [], [], []
    for chunk in flat.split(_CHUNK_SIZE):
        variance, mean = torch.var_mean(chunk.to(dtype), correction=0)
        variances.append(variance.to(torch.float64))
        means.append(mean.to(torch.float64))
        counts.append(chunk.numel())
    variances, means = torch.stack(variances), torch.stack(means)
    weights = means.new_tensor(counts)
    center = torch.dot(means, weights) / flat.numel()
    return (torch.dot(variances + (means - center).square(), weights) / (flat.numel() - 1)).sqrt()


def _index_parameters(parameters, gradient_indices):
    selected = {}
    for name, supplied in gradient_indices.items():
        parameter = parameters[name]
        indices = torch.as_tensor(supplied, device=parameter.device)
        if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name}: expected one-dimensional integer coordinate indices.")
        indices = indices.to(torch.long)
        if not indices.numel():
            continue
        if int(indices.min()) < 0 or int(indices.max()) >= parameter.numel():
            raise ValueError(f"{name}: coordinate index is out of bounds.")
        if not parameter.is_contiguous():
            raise ValueError(f"{name}: indexed neighborhoods require contiguous weights.")
        selected[name] = indices
    if not selected:
        raise ValueError("At least one coordinate must be selected.")
    return selected


@contextmanager
def gaussian_weight_neighborhood(parameters, tensor_stds, *, gamma, seed, coordinates=None):
    originals = {}
    try:
        with torch.no_grad():
            for index, (name, parameter) in enumerate(parameters.items()):
                source = parameter.detach()
                rng = torch.Generator(device=parameter.device)
                rng.manual_seed((seed + 9_176 * index) % (2**63 - 1))
                sigma = gamma * tensor_stds[name]
                dtype = accumulation_dtype(parameter)
                flat = source.reshape(-1)
                if coordinates is None:
                    originals[name] = source
                    perturbed = torch.empty_like(flat, memory_format=torch.contiguous_format)
                    for start in range(0, flat.numel(), _CHUNK_SIZE):
                        pristine = flat[start:start + _CHUNK_SIZE]
                        noise = torch.randn(pristine.shape, dtype=dtype, device=flat.device, generator=rng)
                        perturbed[start:start + pristine.numel()].copy_(noise.mul_(sigma).add_(pristine))
                    parameter.data = perturbed.view(source.shape)
                else:
                    indices = coordinates[name]
                    pristine = flat.index_select(0, indices)
                    originals[name] = pristine
                    for offset in range(0, indices.numel(), _CHUNK_SIZE):
                        chunk = indices[offset:offset + _CHUNK_SIZE]
                        values = pristine[offset:offset + chunk.numel()]
                        noise = torch.randn(values.shape, dtype=dtype, device=flat.device, generator=rng)
                        flat.index_copy_(0, chunk, noise.mul_(sigma).add_(values).to(flat.dtype))
        yield
    finally:
        with torch.no_grad():
            for name, pristine in originals.items():
                if coordinates is None:
                    parameters[name].data = pristine
                else:
                    parameters[name].data.view(-1).index_copy_(0, coordinates[name], pristine)


def compute_nc_msi(model, samples, safety_value, *, parameters=None, k=4, gamma=0.01,
                   seed=42, retain_scores=True, gradient_indices=None):
    parameters = matrix_parameters(model) if parameters is None else dict(parameters)
    if not parameters or len({id(p) for p in parameters.values()}) != len(parameters):
        raise ValueError("Pass a nonempty candidate pool with unique parameter objects.")
    if any(not p.requires_grad or not p.is_floating_point() or p.numel() < 2 or p.is_meta
           for p in parameters.values()):
        raise ValueError("Candidates must be resident floating-point tensors with at least two trainable weights.")
    if type(k) is not int or k < 1 or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("k and gamma must be positive.")
    if gradient_indices is not None and (retain_scores or not gradient_indices or not set(gradient_indices) <= parameters.keys()):
        raise ValueError("Indexed gradients require known candidate names and retain_scores=False.")
    samples = tuple(samples)
    if not samples:
        raise ValueError("At least one attribution sample is required.")

    selected = None
    if gradient_indices is not None:
        selected = _index_parameters(parameters, gradient_indices)
        parameters = {name: parameters[name] for name in selected}

    stats = {}
    with torch.no_grad():
        for name, param in parameters.items():
            stats.setdefault(param.device, []).append((name, _weight_std(param)))
    tensor_stds = {}
    for entries in stats.values():
        names, scalars = zip(*entries)
        tensor_stds.update(zip(names, torch.stack(scalars).tolist()))
    if not all(map(math.isfinite, tensor_stds.values())):
        raise FloatingPointError("Nonfinite weight standard deviation.")

    sums = {}
    training_states = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with collect_gradients(parameters, sums, indices=selected, device="cpu") as backward:
            for state in range(k):
                state_seed = seed + 1_000_003 * state
                with gaussian_weight_neighborhood(parameters, tensor_stds, gamma=gamma,
                                                  seed=state_seed, coordinates=selected):
                    for sample_index, sample in enumerate(samples):
                        objective_seed = state_seed + 37 + 7_919 * sample_index
                        with torch.enable_grad():
                            value = safety_value(sample, seed=objective_seed)
                        if value.ndim or not bool(torch.isfinite(value)):
                            raise ValueError("The safety value must be a finite scalar.")
                        backward(value)
                        del value
    finally:
        for module, was_training in training_states.items():
            module.training = was_training

    for name, param in parameters.items():
        if name in sums:
            sums[name].div_(k * len(samples))
            if not bool(torch.isfinite(sums[name]).all()):
                raise FloatingPointError(f"Nonfinite safety gradient in {name}")
        else:
            shape = param.shape if selected is None else (selected[name].numel(),)
            sums[name] = torch.zeros(shape, dtype=accumulation_dtype(param), device="cpu")
    scores = {name: (mean * tensor_stds[name]).abs() for name, mean in sums.items()} if retain_scores else {}
    return NCMSIResult(scores, sums, tensor_stds)
