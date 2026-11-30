from contextlib import ExitStack, contextmanager

import torch

_INDEX_CHUNK = 1 << 20


def accumulation_dtype(parameter):
    return torch.float64 if parameter.dtype == torch.float64 else torch.float32


def index_dtype_for(numel):
    return torch.int32 if numel <= (1 << 31) - 1 else torch.int64


def gather_flat(flat, indices):
    """Gather elements from a 1D tensor using int32 or int64 indices without upcasting all indices."""
    if indices.dtype == torch.int64 or flat.is_cuda:
        return flat.index_select(0, indices)
    return flat.index_select(0, indices)


def scatter_flat_(flat, indices, values):
    """Scatter 1D values into a 1D tensor supporting int32 indices with bounded temp memory."""
    if indices.dtype == torch.int64:
        return flat.index_copy_(0, indices, values)
    if flat.is_cuda and flat.is_contiguous() and indices.is_contiguous() and values.is_contiguous():
        from ..optimizers._cuda_projection import scatter_flat_cuda
        if scatter_flat_cuda(flat, indices, values):
            return flat
    for start in range(0, indices.numel(), _INDEX_CHUNK):
        stop = start + _INDEX_CHUNK
        flat.index_copy_(0, indices[start:stop].to(torch.long), values[start:stop])
    return flat


@contextmanager
def collect_gradients(parameters, totals, *, indices=None, device=None):
    original_gradients = {name: parameter.grad for name, parameter in parameters.items()}
    selected = {
        name: index.to(parameter.device)
        for name, parameter in parameters.items()
        if indices is not None and (index := indices.get(name)) is not None
    }

    pinned_staging = {}

    def collect(name, parameter):
        gradient = parameter.grad.detach()
        if name in selected:
            gradient = gather_flat(gradient.reshape(-1), selected[name])
        elif indices is not None:
            gradient = gradient.reshape(-1)
        target_device = device or parameter.device
        target_dtype = accumulation_dtype(parameter)
        if str(target_device) == "cpu" and gradient.is_cuda:
            numel = gradient.numel()
            buf = pinned_staging.get(target_dtype)
            if buf is None or buf.numel() < numel:
                buf = torch.empty(numel, dtype=target_dtype, device="cpu", pin_memory=True)
                pinned_staging[target_dtype] = buf
            staging = buf[:numel].view(gradient.shape)
            src = gradient if gradient.dtype == target_dtype else gradient.to(dtype=target_dtype)
            staging.copy_(src, non_blocking=False)
            if name in totals:
                totals[name].add_(staging)
            else:
                totals[name] = staging.clone()
        else:
            gradient = gradient.to(device=target_device, dtype=target_dtype)
            if name in totals:
                totals[name].add_(gradient)
            else:
                totals[name] = gradient
        parameter.grad = None

    with ExitStack() as stack:
        for name, parameter in parameters.items():
            parameter.grad = None
            stack.callback(setattr, parameter, "grad", original_gradients[name])
            handle = parameter.register_post_accumulate_grad_hook(
                lambda param, name=name: collect(name, param)
            )
            stack.callback(handle.remove)
        inputs = tuple(parameters.values())

        def backward(value):
            if value.requires_grad:
                torch.autograd.backward(value, inputs=inputs)

        yield backward
