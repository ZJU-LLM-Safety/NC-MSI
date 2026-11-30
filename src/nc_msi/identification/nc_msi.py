from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch

from ..runtime.gradients import accumulation_dtype, collect_gradients, scatter_flat_


_CHUNK_SIZE = 1 << 20
_PERTURB_CHUNK_SIZE = 8 << 20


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


def _all_weight_stds(parameters):
    if parameters and all(p.is_cuda and p.is_contiguous() for p in parameters.values()):
        from ..optimizers._cuda_projection import weight_stds_cuda
        fast = weight_stds_cuda(parameters)
        if fast is not None:
            return fast
    stats = {}
    for name, param in parameters.items():
        stats.setdefault(param.device, []).append((name, _weight_std(param)))
    tensor_stds = {}
    for entries in stats.values():
        names, scalars = zip(*entries)
        tensor_stds.update(zip(names, torch.stack(scalars).tolist()))
    return tensor_stds


def _index_parameters(parameters, gradient_indices):
    selected = {}
    for name, supplied in gradient_indices.items():
        if name not in parameters:
            raise ValueError(f"{name}: coordinate indices reference an unknown candidate.")
        parameter = parameters[name]
        indices = torch.as_tensor(supplied, device=parameter.device)
        if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name}: expected one-dimensional integer coordinate indices.")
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


@dataclass(frozen=True)
class _PreparedGradientIndices:
    indices: dict[str, torch.Tensor]
    expected: dict[str, tuple]

    def resolve(self, parameters):
        for name, index in self.indices.items():
            original, shape, version = self.expected[name]
            parameter = parameters.get(name)
            if (parameter is not original or parameter.shape != shape
                    or parameter.device != index.device or not parameter.is_contiguous()):
                raise ValueError(f"{name}: prepared indices require the original parameter layout.")
            if version is not None and index._version != version:
                raise ValueError(f"{name}: prepared coordinate indices have changed.")
        if any(version is None for _, _, version in self.expected.values()):
            return _index_parameters(parameters, self.indices)
        return self.indices


def prepare_gradient_indices(parameters, gradient_indices):
    """Validate and place a fixed coordinate selection for reuse across refreshes."""
    indices = _index_parameters(parameters, gradient_indices)
    expected = {
        name: (parameters[name], parameters[name].shape,
               None if index.is_inference() else index._version)
        for name, index in indices.items()
    }
    return _PreparedGradientIndices(indices, expected)


@contextmanager
def gaussian_weight_neighborhood(parameters, tensor_stds, *, gamma, seed, coordinates=None,
                                 pristine_backup=None):
    originals = {}
    scratch = {}
    try:
        with torch.no_grad():
            for index, (name, parameter) in enumerate(parameters.items()):
                source = parameter.detach()
                rng = torch.Generator(device=parameter.device)
                rng.manual_seed((seed + 9_176 * index) % (2**63 - 1))
                sigma = gamma * tensor_stds[name]
                dtype = accumulation_dtype(parameter)
                flat = source.reshape(-1)
                chunk_size = _PERTURB_CHUNK_SIZE if flat.is_cuda else _CHUNK_SIZE
                buf_key = (flat.device, dtype)
                if coordinates is None:
                    if pristine_backup is not None and name in pristine_backup:
                        originals[name] = pristine_backup[name]
                        target_flat = flat
                    else:
                        originals[name] = source
                        target_flat = torch.empty_like(flat, memory_format=torch.contiguous_format)
                    for start in range(0, flat.numel(), chunk_size):
                        pristine = flat[start:start + chunk_size]
                        n = pristine.numel()
                        buf = scratch.get(buf_key)
                        if buf is None or buf.numel() < n:
                            buf = torch.empty(min(max(n, chunk_size), flat.numel()) if buf is None else n,
                                              dtype=dtype, device=flat.device)
                            scratch[buf_key] = buf
                        noise = buf[:n]
                        noise.normal_(generator=rng)
                        target_flat[start:start + n].copy_(noise.mul_(sigma).add_(pristine))
                    if pristine_backup is None or name not in pristine_backup:
                        parameter.data = target_flat.view(source.shape)
                else:
                    indices = coordinates[name]
                    pristine = flat.index_select(0, indices)
                    originals[name] = pristine
                    for offset in range(0, indices.numel(), chunk_size):
                        chunk = indices[offset:offset + chunk_size]
                        values = pristine[offset:offset + chunk.numel()]
                        n = values.numel()
                        buf = scratch.get(buf_key)
                        if buf is None or buf.numel() < n:
                            buf = torch.empty(n, dtype=dtype, device=flat.device)
                            scratch[buf_key] = buf
                        noise = buf[:n]
                        noise.normal_(generator=rng)
                        scatter_flat_(flat, chunk, noise.mul_(sigma).add_(values).to(flat.dtype))
        del scratch
        yield
    finally:
        with torch.no_grad():
            restored_pinned = False
            for name, pristine in originals.items():
                if coordinates is None:
                    if pristine_backup is not None and name in pristine_backup:
                        parameters[name].data.view(-1).copy_(pristine, non_blocking=pristine.is_pinned())
                        if pristine.is_pinned() and parameters[name].is_cuda:
                            restored_pinned = True
                    else:
                        parameters[name].data = pristine
                else:
                    scatter_flat_(parameters[name].data.view(-1), coordinates[name], pristine)
            if restored_pinned:
                torch.cuda.synchronize()


def compute_nc_msi(model, samples, safety_value, *, parameters=None, k=4, gamma=0.01,
                   seed=42, retain_scores=True, gradient_indices=None, accumulate_on_device=False,
                   return_device_gradients=False, on_objective=None,
                   pristine_backup=None, gradient_collector=None, batch_size=4):
    """Estimate NC-MSI and return CPU gradients unless on-device output is requested."""
    parameters = matrix_parameters(model) if parameters is None else dict(parameters)
    if not parameters or len({id(p) for p in parameters.values()}) != len(parameters):
        raise ValueError("Pass a nonempty candidate pool with unique parameter objects.")
    if any(not p.requires_grad or not p.is_floating_point() or p.numel() < 2 or p.is_meta
           for p in parameters.values()):
        raise ValueError("Candidates must be resident floating-point tensors with at least two trainable weights.")
    if type(k) is not int or k < 1 or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("k and gamma must be positive.")
    if gradient_indices is not None and retain_scores:
        raise ValueError("Indexed gradients require retain_scores=False.")
    if return_device_gradients and (not accumulate_on_device or retain_scores):
        raise ValueError("Device gradient output requires device accumulation without retaining scores.")
    samples = tuple(samples)
    if not samples:
        raise ValueError("At least one attribution sample is required.")

    selected = None
    if isinstance(gradient_indices, _PreparedGradientIndices):
        selected = gradient_indices.resolve(parameters)
    elif gradient_indices is not None:
        selected = _index_parameters(parameters, gradient_indices)
    if selected is not None:
        parameters = {name: parameters[name] for name in selected}

    with torch.no_grad():
        tensor_stds = _all_weight_stds(parameters)
    if not all(map(math.isfinite, tensor_stds.values())):
        raise FloatingPointError("Nonfinite weight standard deviation.")

    sums = {}
    training_states = {module: module.training for module in model.modules()}
    model.eval()
    batch_fn = getattr(safety_value, "batch_evaluate", None)
    collector_ctx = (
        gradient_collector
        if gradient_collector is not None
        else collect_gradients(parameters, sums, indices=selected,
                               device=None if accumulate_on_device else "cpu")
    )
    try:
        with collector_ctx as backward:
            for state in range(k):
                state_seed = seed + 1_000_003 * state
                with gaussian_weight_neighborhood(parameters, tensor_stds, gamma=gamma,
                                                  seed=state_seed, coordinates=selected,
                                                  pristine_backup=pristine_backup):
                    if batch_fn is not None and batch_size > 1 and len(samples) > 1:
                        for start in range(0, len(samples), batch_size):
                            chunk = samples[start:start + batch_size]
                            chunk_seeds = [state_seed + 37 + 7_919 * (start + j) for j in range(len(chunk))]
                            with torch.enable_grad():
                                value = batch_fn(chunk, seeds=chunk_seeds)
                            if value.ndim or not bool(torch.isfinite(value)):
                                raise ValueError("The safety value must be a finite scalar.")
                            backward(value)
                            del value
                            if on_objective is not None:
                                on_objective(state * len(samples) + start + len(chunk), k * len(samples))
                    else:
                        for sample_index, sample in enumerate(samples):
                            objective_seed = state_seed + 37 + 7_919 * sample_index
                            with torch.enable_grad():
                                value = safety_value(sample, seed=objective_seed)
                            if value.ndim or not bool(torch.isfinite(value)):
                                raise ValueError("The safety value must be a finite scalar.")
                            backward(value)
                            del value
                            if on_objective is not None:
                                on_objective(state * len(samples) + sample_index + 1, k * len(samples))
    finally:
        for module, was_training in training_states.items():
            module.training = was_training

    if gradient_collector is not None:
        return NCMSIResult({}, sums, tensor_stds)

    finite_checks = {}
    for name, param in parameters.items():
        if name in sums:
            gradient = sums[name] if return_device_gradients else sums[name].cpu()
            sums[name] = gradient.div_(k * len(samples))
            finite_checks.setdefault(gradient.device, []).append((name, torch.isfinite(gradient).all()))
        else:
            shape = param.shape if selected is None else (selected[name].numel(),)
            device = param.device if return_device_gradients else "cpu"
            sums[name] = torch.zeros(shape, dtype=accumulation_dtype(param), device=device)
    for checks in finite_checks.values():
        if not bool(torch.stack([finite for _, finite in checks]).all()):
            invalid = next(name for name, finite in checks if not bool(finite))
            raise FloatingPointError(f"Nonfinite safety gradient in {invalid}")
    scores = {name: mean.mul(tensor_stds[name]).abs_() for name, mean in sums.items()} if retain_scores else {}
    return NCMSIResult(scores, sums, tensor_stds)
