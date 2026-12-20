"""Generate then score one frozen split. No reference files are read by the predictor."""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from generate import generate, MODES, SPLITS, HERE
from score import metrics, quality, footprint
from score.data import manifest, observation, prediction, reference, require, sha
from score.details import details, extras, first_landmarks, write_csv, write_json, ratio
from score.tracker import Tracker


def score(split, pred, out, truth=None):
    start = time.perf_counter()
    torch.set_num_threads(1 if split == "fresh" else 2)
    source = HERE/split
    config = manifest(source)
    items = config["samples"]
    n = len(items)
    names = [r["file"] for r in items]
    require(sorted(f.name for f in pred.glob("*.npz")) == names, "Incomplete or mixed prediction set")
    signatures = {name: sha(pred/name) for name in names}
    tracker = Tracker(config["tracker"])
    boot = metrics.Bootstrap(n)
    tables = {k: [] for k in ("pairs", "directions", "events", "positions")}
    extra = {k: [] for k in ("windows", "static", "static_frames", "horizons", "rgb_tracking")}
    image_rows, clips, frames = [], [], []
    for i, row in enumerate(items):
        name = row["file"]
        x0 = observation(source/"inputs"/name, row)
        q, rgb = prediction(pred/name, x0)
        require(signatures[name] == sha(pred/name), "Prediction changed while scoring")
        require(np.all((q[..., 25:] >= 0) & (q[..., 25:] <= 1)), "Invalid event probabilities")
        tracks = tracker(rgb)
        ref = reference(source/"references"/name, row)
        metrics.score_source(i, row["seed"], q, tracks, ref, tables)
        details(metrics, i, row["seed"], q, rgb, first_landmarks(tracker, rgb), tracks, ref, extra)
        if truth is not None:
            gt, mask = quality.load_truth(truth, split, row, x0)
            for j in range(5):
                y = rgb[j, quality.TICKS]
                stats = quality.va.quality(y, gt[j], mask[j])
                changes = quality.temporal(y, gt[j], mask[j])
                image_rows.append(dict(parent=i, seed=row["seed"], branch=j, **stats, **changes))
            footprint.one_parent(truth, split, i, row, x0, q, rgb, clips, frames)
        print(f"{split} scored {i+1}/{n}", flush=True)
    su = metrics.summarize(tables, n)
    for key, rows in {**tables, **extra}.items():
        write_csv(out/(key+".csv"), rows)
    write_json(out/"summary.json", su)
    write_json(out/"extra.json", extras(boot, extra))
    if truth is not None:
        quality.report(out/"quality", split, n, image_rows, boot)
        footprint.report(out/"footprint", split, n, clips, frames, boot)
    reports = {f.relative_to(out).as_posix(): sha(f) for f in out.rglob("*")
               if f.suffix in (".csv", ".json") and f.parent.name != "predictions"}
    code = {f.relative_to(HERE).as_posix(): sha(f) for f in [Path(__file__).resolve(), HERE/"generate.py",
                                                             *sorted((HERE/"score").glob("*.py"))]}
    write_json(out/"receipt.json", dict(split=split, predictions=signatures, reports=reports,
        manifest=sha(source/"manifest.json"), code=code, numpy=np.__version__, torch=str(torch.__version__),
        seconds=time.perf_counter()-start))
    data = su["pairs"]["return"]
    print("RGB direction", ratio(data["all"]["accuracy"]))
    print("Changed lift", ratio(data["changed"]["exact"]))
    print("False change", ratio(data["same"]["false_change"]))
    print("Joint", ratio(data["changed"]["joint"]))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--split", choices=SPLITS, required=True)
    args.add_argument("--out", type=Path, required=True, help="New output directory")
    args.add_argument("--truth", type=Path, help="Unpacked RGB and mask directory (optional)")
    group = args.add_mutually_exclusive_group()
    group.add_argument("--pred", type=Path, help="Use existing predictions in place of generation")
    group.add_argument("--mode", choices=MODES, default="matched")
    cfg = args.parse_args()
    if cfg.truth is not None:
        require((cfg.truth/cfg.split).is_dir(), "Expected <truth>/<split> directory")
    cfg.out.mkdir(parents=True, exist_ok=True)
    require(not any(cfg.out.iterdir()), "Output directory must be empty")
    pred = cfg.pred
    if pred is None:
        pred = cfg.out/"predictions"
        generate(cfg.split, cfg.mode, pred)
    score(cfg.split, pred, cfg.out, cfg.truth)


if __name__ == "__main__":
    main()
