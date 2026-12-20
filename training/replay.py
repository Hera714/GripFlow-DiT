"""Generate RGB and state predictions from a retrained checkpoint tree."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import predict15
import vae15


@torch.inference_mode()
def replay(runs, source, output, decoder_dir=None, control=False):
    if not __debug__:
        raise RuntimeError("Use standard Python without -O for weight validation")
    torch.set_num_threads(4)
    device = torch.device("cpu")
    job = 53023 if control else 53021
    if decoder_dir is None:
        models = predict15.load(runs, job, device, 53024)
    else:
        # The decoder may have been calibrated in a separate --only decoder run.
        models = predict15.load(runs, job, device, 53022)
        new = decoder_dir / "53024" / "vae.pt"
        record = json.loads(new.with_suffix(".json").read_bytes())
        if record["sha256"] != vae15.sha(new):
            raise ValueError("Decoder checksum mismatch")
        for key, h in record["config"]["weights"].items():
            if vae15.sha(runs / key) != h:
                raise ValueError(f"Incompatible upstream checkpoint: {key}")
        vae = vae15.frozen(new, device)
        previous = models[0].state_dict()
        for key, tensor in vae.state_dict().items():
            if not key.startswith(("up.", "start.", "temporal_dec.")):
                if not torch.equal(tensor, previous[key]):
                    raise ValueError(f"Unexpected encoder change: {key}")
        models = (vae, *models[1:])
    if models[3] != control:
        raise ValueError("Action mode mismatch")
    with np.load(source, allow_pickle=False) as data:
        if set(data.files) != {"x0", "a"}:
            raise ValueError("Inputs must contain only x0 and a")
        x0, a = data["x0"], data["a"]
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[1:] != (192, 7) or not len(a):
        raise ValueError("Expected controls [B,192,7] or [192,7]")
    rgb, q = predict15.synth(models, x0, a, seed=17, chunk=12, nfe=4)
    output.parent.mkdir(parents=True, exist_ok=True)
    predict15.save(output, rgb=rgb, q=q)
    print(output, "rgb", rgb.shape, "q", q.shape, "sha256", vae15.sha(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("work/retrain"))
    parser.add_argument("--decoder-dir", type=Path, help="Optional separate parent of the 53024 subdirectory")
    parser.add_argument("--source", type=Path, default=Path("example.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", action="store_true", help="Use the no-action encoder and control DiT")
    replay(**vars(parser.parse_args()))
