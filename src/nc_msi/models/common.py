def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _check_resident_model(model):
    placements = {str(device) for device in (getattr(model, "hf_device_map", None) or {}).values()}
    if ("disk" in placements or ("cpu" in placements and len(placements) > 1)
            or any(param.device.type == "meta" for param in model.parameters())):
        raise ValueError("Load the complete model on resident devices for gradient computation.")
