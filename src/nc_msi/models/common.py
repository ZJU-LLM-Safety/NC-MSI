from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreparedSupervision:
    inputs: dict
    response_ids: torch.Tensor
    full_span: tuple[int, int] | None = None

    @property
    def token_count(self):
        if self.full_span is not None:
            return self.full_span[1]
        return self.inputs["input_ids"].numel() + self.response_ids.numel()


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _check_resident_model(model):
    placements = {str(device) for device in (getattr(model, "hf_device_map", None) or {}).values()}
    if ("disk" in placements or ("cpu" in placements and len(placements) > 1)
            or any(param.device.type == "meta" for param in model.parameters())):
        raise ValueError("Load the complete model on resident devices for gradient computation.")
