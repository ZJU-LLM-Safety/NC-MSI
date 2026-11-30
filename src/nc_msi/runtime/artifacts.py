from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import torch

from .gradients import scatter_flat_


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_bank(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / "nc_msi_bank.pt"
        torch.save(data, temp_path)
        path.hardlink_to(temp_path)


def save_model(path, target, metrics, provenance):
    path.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=".nc-msi-", dir=path.parent))
    try:
        target.model.save_pretrained(directory, safe_serialization=True)
        target.processor.save_pretrained(directory)
        (directory / "nc_msi_training.json").write_text(
            json.dumps({"run": provenance, "steps": metrics}, indent=2) + "\n", encoding="utf-8"
        )
        if path.exists():
            raise FileExistsError(path)
        directory.rename(path)
    finally:
        if directory.exists():
            shutil.rmtree(directory)


def load_bank(path):
    bank = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if bank.get("schema") not in (1, 2):
        raise ValueError("Unsupported NC-MSI bank format.")
    return bank


def save_coordinate_checkpoint(path, target, parameters, selection, *, bank_path, selection_key):
    weights = {
        name: parameter.detach().view(-1).index_select(0, selection[name]).cpu()
        for name, parameter in parameters.items()
    }
    save_bank(path, {
        "format": "coordinate-checkpoint-v1",
        "target": target,
        "bank": str(bank_path.resolve()),
        "bank_sha256": file_sha256(bank_path),
        "selection_key": selection_key,
        "weights": weights,
    })


@torch.no_grad()
def restore_coordinate_checkpoint(path, model, checkpoint):
    artifact = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if artifact.get("format") != "coordinate-checkpoint-v1":
        raise ValueError("Unsupported coordinate checkpoint format.")
    if Path(artifact["target"]["model"]).resolve() != Path(checkpoint).resolve():
        raise ValueError("The coordinate checkpoint was made from a different model.")
    bank_path = Path(artifact["bank"])
    if file_sha256(bank_path) != artifact["bank_sha256"]:
        raise ValueError("The coordinate checkpoint's attribution bank changed.")
    bank = load_bank(bank_path)
    selection = {name: indices for name, indices in bank[artifact["selection_key"]].items() if indices.numel()}
    if bank["target"] != artifact["target"] or selection.keys() != artifact["weights"].keys():
        raise ValueError("The coordinate checkpoint does not match the attribution bank.")
    parameters = dict(model.named_parameters())
    for name, indices in selection.items():
        parameter = parameters[name]
        weights = artifact["weights"][name]
        if list(parameter.shape) != bank["inventory"][name] or weights.shape != indices.shape:
            raise ValueError(f"Coordinate checkpoint shape mismatch for {name}.")
        scatter_flat_(parameter.view(-1), indices.to(parameter.device), weights.to(parameter))
