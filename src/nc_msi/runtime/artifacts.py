from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import torch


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
