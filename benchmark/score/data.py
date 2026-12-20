"""Benchmark file integrity, time axes, and input contract."""
import hashlib
import json
from pathlib import Path

import numpy as np

# Hash the JSON values so a platform's line endings do not affect the benchmark.
MANIFESTS = {
    "test": ("0158ef0418cd3f080de6d2218dbc7130883f8b3e1dbae35e0940d7b7db24774f", 24),
    "dev": ("c99fbcdb57e4a16cffaa4cb43778448c7f388baa62da729e955d24f6ff9e1784", 12),
    "fresh": ("0362d571f120e174afadbc9194f8e963eb45f7bb50bb444b5239104912c91022", 8),
}
SHAPE = (6, 192)
EVENTS = ("contact", "grasp", "lift", "basket_contact", "inside", "stable")
OBJECTS = ("can", "box")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest(root):
    expected_hash, N = MANIFESTS[root.name]
    doc = json.loads((root / "manifest.json").read_bytes())
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    require(digest(canonical) == expected_hash, "Unexpected benchmark version or manifest")
    entries = doc["samples"]
    expected = [f"{i:03d}.npz" for i in range(N)]
    require([r["file"] for r in entries] == expected, "Incomplete source list")
    for key in ("initial", "source", "x0", "actions", "seed"):
        require(len({r[key] for r in entries}) == N, f"Repeated {key}")
    require(tuple(doc["events"]) == EVENTS and tuple(doc["objects"]) == OBJECTS, "Wrong channel order")
    return doc


def observation(path, item):
    require(sha(path) == item["input"], f"Input checksum failed for {path.name}")
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == {"x0", "a"}, "Input must contain only x0 and a")
        frame, a = f["x0"], f["a"]
    require(frame.shape == (128, 128, 3) and frame.dtype == np.uint8, "Invalid first frame")
    require(a.shape == SHAPE + (7,) and a.dtype == np.float32 and np.max(np.abs(a)) <= 1, "Invalid actions")
    require(digest(frame.tobytes()) == item["x0"] and digest(a.tobytes()) == item["actions"], "Source mismatch")

    # Check that interventions are applied to the same reference program.
    d = item["dwell"]
    expected = np.repeat(a[:1], 6, axis=0)
    for j, sign in ((1, 1), (2, -1)):
        expected[j, d + 72:d + 81, 1] += sign * item["amplitude_mm"] / (9 * 12.8)
    for j, t in ((3, d + 23), (4, d + 119)):
        expected[j, t:t + 21, 6] = -1
    expected[5, :, :6] = 0
    expected[5, :, 6] = -1
    require(np.allclose(a, expected, atol=2e-7, rtol=0), "Invalid branch intervention")
    require(np.all(a[:4, 96:] == a[:1, 96:]), "Second-half commands differ")
    return frame


def reference(path, item):
    require(sha(path) == item["reference"], f"Reference checksum failed for {path.name}")
    with np.load(path, allow_pickle=False) as f:
        require(int(f["seed"]) == item["seed"], "Reference belongs to another source")
        result = {k: f[k] for k in ("tracked", "visible", "world", "hand", "flags")}
    for k, shape in (("tracked", (2, 2)), ("visible", (2,)), ("world", (2, 3)),
                     ("hand", (2,)), ("flags", (2, 6))):
        require(result[k].shape == SHAPE + shape, f"Unexpected reference shape for {k}")
    flags = result["flags"]
    require(not (flags[..., 2] & ~flags[..., 1]).any(), "True lift requires a grasp")
    return result


def prediction(path, initial):
    with np.load(path, allow_pickle=False) as f:
        require({"q", "rgb"}.issubset(f.files), "Prediction needs q and rgb")
        q, rgb = f["q"], f["rgb"]
    require(q.shape == SHAPE + (37,) and q.dtype == np.float32 and np.isfinite(q).all(), "Invalid q")
    require(rgb.shape == (6, 193, 128, 128, 3) and rgb.dtype == np.uint8, "Invalid rgb")
    require(np.all(rgb[:, 0] == initial), f"Mismatched first frame for {path.name}")
    return q, rgb
