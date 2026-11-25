from contextlib import ExitStack, contextmanager

import torch


def accumulation_dtype(parameter):
    return torch.float64 if parameter.dtype == torch.float64 else torch.float32


@contextmanager
def collect_gradients(parameters, totals, *, indices=None, device=None):
    original_gradients = {name: parameter.grad for name, parameter in parameters.items()}
    selected = {
        name: index.to(parameter.device)
        for name, parameter in parameters.items()
        if indices is not None and (index := indices.get(name)) is not None
    }

    def collect(name, parameter):
        gradient = parameter.grad.detach()
        if name in selected:
            gradient = gradient.reshape(-1).index_select(0, selected[name])
        elif indices is not None:
            gradient = gradient.reshape(-1)
        gradient = gradient.to(device=device or parameter.device, dtype=accumulation_dtype(parameter))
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
