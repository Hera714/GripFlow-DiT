"""Train GripFlow-DiT from the published training tensors.

Run from the repository root using python -m training.train. Each component has
an exclusive output directory. No test or development inputs are required.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

import action15
import flow15
import vae15
from . import calibrate, inputs, warmup
from .inputs import training_tensors  # Imported at runtime by action15.prepare.


CONFIG = Path(__file__).with_name("config.json")
COMPONENTS = {
    "action": "53019", "vae": "53020", "flow": "53021",
    "warmup": "53022", "control": "53023", "decoder": "53024",
}


def digest(runs, filename, default):
    """Check against either a new training receipt or the published checksum."""
    path = runs / filename
    actual = vae15.sha(path)
    receipt = path.with_suffix(".json")
    expected = json.loads(receipt.read_bytes())["sha256"] if receipt.exists() else default
    if actual != expected:
        raise ValueError(f"Invalid input checkpoint: {filename}")
    return actual


def bind(cfg, runs):
    """Bind a fresh run to the actual checksums of its frozen predecessors."""
    cfg["runs"] = str(runs)
    if cfg["stage"] == "flow":
        names = [f"{cfg['vae']}/vae.pt", f"{cfg['action']}/{cfg['mode']}/action.pt"]
        cfg["hashes"] = [digest(runs, name, h) for name, h in zip(names, cfg["hashes"])]
    elif cfg["stage"] == "detail":
        cfg["sha256"] = digest(runs, "53020/vae.pt", cfg["sha256"])
    elif cfg["stage"] == "detail16":
        cfg["weights"] = {k: digest(runs, k, h) for k, h in cfg["weights"].items()}
        cfg["sha256"] = cfg["weights"]["53020/vae.pt"]


def run_component(name, cfg, rgb, device, out, runs, smoke):
    bind(cfg, runs)
    if smoke:
        cfg.update(steps=1, batch=2, smoke=True)
    dest = out / COMPONENTS[name]
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Starting {name} in {dest}", flush=True)
    start = time.perf_counter()
    if name == "action":
        for mode in cfg["modes"]:
            action15.fit(dest / mode, device, steps=cfg["steps"], batch=cfg["batch"],
                         no_action=mode == "none")
    elif name == "vae":
        vae15.fit(dest, rgb, device, steps=cfg["steps"], batch=cfg["batch"])
    elif name in ("flow", "control"):
        flow15.fit(dest, rgb, device, cfg)
    elif name == "warmup":
        warmup.calibrate(dest, rgb, device, cfg)
    elif name == "decoder":
        calibrate.fit(dest, rgb, device, cfg, small=smoke)
    outputs = {p.relative_to(dest).as_posix(): vae15.sha(p)
               for p in sorted(dest.rglob("*")) if p.is_file()}
    receipt = dict(files=outputs, torch=str(torch.__version__), numpy=np.__version__,
                   seconds=time.perf_counter() - start, device=str(device),
                   config_sha256=vae15.sha(CONFIG), smoke=smoke)
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Finished {name} in {receipt['seconds']:.2f} seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train"),
                        help="Directory with manifest.json and six NPZ files")
    parser.add_argument("--rgb", type=Path, help="Optional alternate directory for the two RGB NPZs")
    parser.add_argument("--out", type=Path, default=Path("work/retrain"),
                        help="New checkpoint tree; existing components are never overwritten")
    parser.add_argument("--only", choices=COMPONENTS, help="Run one component only")
    parser.add_argument("--weights", type=Path,
                        help="Use with --only to read upstream weights from another tree")
    parser.add_argument("--skip-control", action="store_true",
                        help="Omit the no-action model and its accompanying DiT")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-data", action="store_true", help="CPU data integrity audit only")
    mode.add_argument("--smoke", action="store_true",
                      help="CPU only, one step per component, short calibration cache; not a trained model")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use standard Python without -O so checkpoint and alignment assertions run")
    if args.weights and not args.only:
        parser.error("--weights requires --only")
    if args.out.resolve() == (CONFIG.parent.parent / "runs").resolve():
        parser.error("Keep the original runs/ read-only; select another --out")
    if args.only == "control" and args.skip_control:
        parser.error("Cannot combine --only control with --skip-control")
    stages = [args.only] if args.only else list(COMPONENTS)
    configs = json.loads(CONFIG.read_bytes())
    if args.skip_control:
        if "control" in stages:
            stages.remove("control")
        configs["53019"]["modes"] = ["full"]
    if not args.check_data:
        for name in stages:
            dest = args.out / COMPONENTS[name]
            if dest.exists():
                raise FileExistsError(f"{dest} exists; choose another --out or a missing --only component")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    inputs.DATA = args.data
    rgb = args.rgb or args.data
    action15._visual()  # Verify the frozen visual calibration as well as all training sources.
    print(json.dumps(inputs.check(rgb)), flush=True)
    if args.check_data:
        return
    if args.smoke:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("Full training needs a CUDA GPU with BF16 support; use --smoke for CPU validation")
        device = torch.device("cuda")
        print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
    for name in stages:
        run_component(name, configs[COMPONENTS[name]], rgb, device, args.out,
                      args.weights or args.out, args.smoke)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
