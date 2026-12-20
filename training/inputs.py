"""Train split only. Verify checksums, tensor shapes, row identities and timing."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import vae15

# The data module is shared by the CLI and by action15.prepare's deferred import.
DATA = Path("data/train")
MANIFEST_SHA = "048e1b5035d75738999772c2f295d2f858b4d5510e9bbc6fa431dd5f8eb56cd8"


def training_tensors():
    """Read the four aligned action batches in their canonical order."""
    path = DATA / "manifest.json"
    if vae15.sha(path) != MANIFEST_SHA:
        raise ValueError(f"Unexpected action manifest: {path}")
    manifest = json.loads(path.read_bytes())
    parts = {key: [] for key in manifest["fields"]}
    for info in manifest["parts"]:
        path = DATA / info["name"]
        if vae15.sha(path) != info["sha256"]:
            raise ValueError(f"Training archive checksum mismatch for {path.name}")
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != set(parts):
                raise ValueError(f"Unexpected fields in {path.name}")
            for key in parts:
                parts[key].append(z[key])
    result = {}
    for key, arrays in parts.items():
        tensor = np.concatenate(arrays)
        info = manifest["fields"][key]
        if list(tensor.shape) != info["shape"] or str(tensor.dtype) != info["dtype"]:
            raise ValueError(f"Shape or dtype mismatch for {key}")
        if (
            not np.isfinite(tensor).all()
            or hashlib.sha256(tensor.tobytes()).hexdigest() != info["sha256"]
        ):
            raise ValueError(f"Invalid or reordered tensor for {key}")
        result[key] = torch.from_numpy(tensor)
    if len(result["a"]) != 1448 or result["groups"].unique().numel() != 228:
        raise ValueError("Unexpected training set size")
    return result


def check(rgb_dir):
    """Check the sparse RGB frames against the dense states, including t=0."""
    data = training_tensors()
    summary = {"trajectories": len(data["a"]), "parents": len(data["groups"].unique())}
    nrows = nframes = 0
    for i, (name, digest) in enumerate(vae15.HASHES.items()):
        src = rgb_dir / name
        if vae15.sha(src) != digest:
            raise ValueError(f"RGB archive checksum mismatch for {src}")
        width, start, length = ((4, 0, 17), (5, 1064, 20))[i]
        with np.load(src, allow_pickle=False) as z:
            rgb, ids, frames = z["rgb"], z["id"], z["idx"]
            expected_ids = start + np.arange(64 * (width + 1)).reshape(64, -1)[:, :-1].ravel()
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_array_equal(z["seed"], data["groups"][ids].numpy())
            if not (rgb.shape == (64 * width, length, 128, 128, 3) and rgb.dtype == np.uint8):
                raise ValueError("Unexpected RGB tensor")
            if not (np.all(frames[:, 0] == 0) and np.all(np.diff(frames, axis=1) > 0)
                    and np.max(frames) <= 192):
                raise ValueError("Unexpected RGB frame indices")
            if not np.all(rgb[:, 0].reshape(64, width, 128, 128, 3) == rgb[::width, None, 0]):
                raise ValueError("Mismatched initial frames within a parent")
            np.testing.assert_array_equal(z["q"], data["q"][ids[:, None], frames].numpy())
            nrows += len(ids)
            nframes += frames.size
            del rgb
    summary.update(rgb_trajectories=nrows, rgb_samples=nframes, visual_sha256=vae15.sha(
        Path(__file__).resolve().parents[1] / "weights" / "visual.pt"))
    return summary
