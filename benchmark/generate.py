"""Generate one complete split on CPU without loading any reference trajectories."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from score.data import observation, sha, require
import predict15

SPLITS = {"dev": 12, "test": 24, "fresh": 8}
MODES = ("matched", "shuffle", "none", "decoder", "base_vae")


@torch.inference_mode()
def generate(split, mode, dest):
    sigma = json.loads((ROOT / "selection.json").read_bytes())
    require((sigma["job"], sigma["detail"], sigma["seed"], sigma["chunk"], sigma["nfe"])
            == (53021, 53024, 17, 12, 4), "Unexpected sampler or frozen weights")
    for name, digest in sigma["sha256"].items():
        require(sha(ROOT/name) == digest, "Invalid bundle weight " + name)
    torch.set_num_threads(4)
    runs = ROOT / "runs"
    job = 53023 if mode == "none" else 53021
    decoder = {"decoder": 53022, "base_vae": None}.get(mode, 53024)
    models = predict15.load(runs, job, torch.device("cpu"), decoder)
    require(models[3] == (mode == "none"), "Wrong action encoder")
    source = HERE / split
    items = json.loads((source/"manifest.json").read_bytes())["samples"]
    expected = [f"{i:03}.npz" for i in range(SPLITS[split])]
    require([row["file"] for row in items] == expected, "Unexpected source order")
    controls = []
    for row in items:
        path = source/"inputs"/row["file"]
        x = observation(path, row)
        with np.load(path, allow_pickle=False) as f:
            controls.append((x, f["a"]))
    receipt = dict(split=split, mode=mode, device="cpu", threads=4, torch=str(torch.__version__),
        numpy=np.__version__, seed=17, chunk=12, nfe=4, flow=job, decoder=decoder or 53020,
        weights=torch.load(runs/str(job)/"flow.pt", map_location="cpu", weights_only=True)["hashes"],
        flow_sha256=sha(runs/str(job)/"flow.pt"), decoder_sha256=sha(runs/str(decoder or 53020)/"vae.pt"),
        permutation=np.random.default_rng(17).permutation(192).tolist() if mode == "shuffle" else None,
        files=[])
    dest.mkdir(parents=True, exist_ok=False)
    for i, ((x, a), row) in enumerate(zip(controls, items)):
        start = time.perf_counter()
        rgb, q = predict15.synth(models, x, a, seed=17, chunk=12, nfe=4, shuffle=mode=="shuffle")
        elapsed = time.perf_counter() - start
        require(np.all(rgb[:, 0] == x) and np.isfinite(q).all(), "Bad prediction")
        if mode == "none":
            require(np.all(rgb == rgb[:1]) and np.all(q == q[:1]), "Control received action information")
        name = row["file"]
        predict15.save(dest/name, rgb=rgb, q=q)
        receipt["files"].append(dict(file=name, input_sha256=row["input"], seed=row["seed"],
                                     seconds=elapsed, sha256=sha(dest/name)))
        print(f"{split}/{mode} {i+1}/{len(items)} {elapsed:.2f}s", flush=True)
    (dest/"prediction.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--mode", choices=MODES, default="matched")
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    generate(**vars(args))
