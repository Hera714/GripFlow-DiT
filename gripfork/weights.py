"""Read tensor-only CPU checkpoints after verifying the local file digest."""

from pathlib import Path
import hashlib
import json

import torch

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(name, checkpoint=None):
    folder = WEIGHTS if checkpoint is None else Path(checkpoint)
    expected = json.loads((folder / "sha256.json").read_text(encoding="utf-8"))[name]
    path = folder / name
    if sha256(path) != expected:
        raise ValueError(f"Weight checksum mismatch for {name}")
    return torch.load(path, map_location="cpu", weights_only=True)


def frozen(net, name, checkpoint=None):
    net.load_state_dict(load(name, checkpoint))
    return net.eval().requires_grad_(False)
