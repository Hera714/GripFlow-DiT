"""Per-source supplementary metrics, all times on the physical control grid."""
import csv
import json

import numpy as np
import torch
from .data import OBJECTS, EVENTS
from .net import shrink, decode

def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(data):
    if not data["n"]:
        return "n/a"
    ci = data["ci95"]
    interval = f" [{100*ci[0]:.2f}, {100*ci[1]:.2f}]%" if ci else ""
    return f"{data['points']:g}/{data['n']} ({100*data['mean']:.2f}%){interval}"


@torch.inference_mode()
def first_landmarks(tracker, rgb):
    # Tracker.__call__ discards x0. Repeat its first 64-frame batch solely for
    # the supplemental last-frame RGB drift diagnostic.
    x = shrink(np.ascontiguousarray(rgb[0, :64]))
    xy, confidence = decode(tracker.model((x.float() / 255.0 - .35) * 4))
    pts = xy[0, :2].numpy()
    pts[confidence[0, :2].numpy() < tracker.threshold[:2]] = np.nan
    return pts


def details(module, parent, seed, q, rgb, initial_xy, tracks, ref, rows):
    world = q[..., 17:23].astype(float).reshape(6, 192, 2, 3)
    xy = q[..., 13:17].astype(float).reshape(6, 192, 2, 2)
    err = module.norm(world - ref["world"]) * 1000
    hand = module.norm(q[..., :2].astype(float) - ref["hand"])
    prob = q[..., 25:].reshape(6, 192, 6, 2).transpose(0, 1, 3, 2)
    source = dict(parent=parent, seed=seed)
    for obj, name in enumerate(OBJECTS):
        valid = np.isfinite(tracks[:5, :, obj]).all(-1) & ref["visible"][:5, :, obj]
        gt_valid = np.isfinite(ref["tracked"][:5, :, obj]).all(-1)
        distance = module.norm(tracks[:5, :, obj] - ref["tracked"][:5, :, obj])
        both = valid & gt_valid
        rows["rgb_tracking"].append(dict(**source, object=name,
            visible=int(ref["visible"][:5, :, obj].sum()), predicted=int(valid.sum()),
            matched=int(both.sum()), error_px=float(distance[both].mean()) if both.any() else None,
            end_count=int(both[:, -1].sum()),
            end_px=float(distance[:, -1][both[:, -1]].mean()) if both[:, -1].any() else None))
        last = module.norm(tracks[5, -1, obj] - initial_xy[obj])
        rows["static"].append(dict(**source, object=name,
            drift_mm=float(module.norm(world[5, -1, obj] - world[5, 0, obj]) * 1000),
            drift_px=float(module.norm(xy[5, -1, obj] - xy[5, 0, obj])),
            rgb_end_drift_px=float(last) if np.isfinite(last) else None))
    rows["static_frames"].append(dict(**source,
        initial_to_last_mae=float(np.abs(rgb[5, -1].astype(np.int16) - rgb[5, 0]).mean()),
        first_to_last_mae=float(np.abs(rgb[5, -1].astype(np.int16) - rgb[5, 1]).mean())))
    for j in range(5):
        for obj, (lo, hi) in enumerate(((96, 192), (0, 96))):
            for k, event in enumerate(EVENTS):
                true = module.first(ref["flags"][j, lo:hi, obj, k])
                pred = module.first(prob[j, lo:hi, obj, k] >= .5)
                rows["windows"].append(dict(**source, branch=j, object=OBJECTS[obj],
                    start=lo+1, end=hi, event=event, gt=int(true is not None), pred=int(pred is not None),
                    gt_step=lo+true if true else None, pred_step=lo+pred if pred else None,
                    abs_ms=50*abs(true-pred) if true and pred else None))
        for lo, hi in ((0, 64), (64, 128), (128, 160), (160, 192)):
            r = dict(**source, branch=j, start=lo+1, end=hi)
            for key, arr in (("hand_px", hand[j]), ("can_mm", err[j, :, 0]), ("box_mm", err[j, :, 1])):
                r[key+"_segment"] = float(arr[lo:hi].mean())
                r[key+"_cumulative"] = float(arr[:hi].mean())
                r[key+"_end"] = float(arr[hi-1])
            rows["horizons"].append(r)


def extras(boot, rows):
    events, static, tracking = {}, {}, {}
    for obj in OBJECTS:
        events[obj] = {}
        for event in EVENTS:
            group = [r for r in rows["windows"] if r["object"] == obj and r["event"] == event]
            tp = sum(r["gt"] * r["pred"] for r in group)
            fp = sum(r["pred"] for r in group) - tp
            fn = sum(r["gt"] for r in group) - tp
            events[obj][event] = dict(n=len(group), tp=tp, fp=fp, fn=fn, tn=len(group)-tp-fp-fn,
                                      onset_mae_ms=boot.value(group, "abs_ms"))
        group = [r for r in rows["static"] if r["object"] == obj]
        static[obj] = {k: boot.value(group, k) for k in ("drift_mm", "drift_px", "rgb_end_drift_px")}
        rgb = [r for r in rows["rgb_tracking"] if r["object"] == obj]
        counts = {k: sum(x[k] for x in rgb) for k in ("visible", "predicted", "matched", "end_count")}
        tracking[obj] = dict(**counts, missing=counts["visible"]-counts["predicted"],
                             source_mean_px=boot.value(rgb, "error_px"), source_end_px=boot.value(rgb, "end_px"))
    static["object_drift_mm"] = boot.value(rows["static"], "drift_mm")
    static["images"] = {k: boot.value(rows["static_frames"], k)
                        for k in ("initial_to_last_mae", "first_to_last_mae")}
    horizons = {}
    for hi in (64, 128, 160, 192):
        data = [r for r in rows["horizons"] if r["end"] == hi]
        horizons[hi] = {k: boot.value(data, k) for k in data[0]
                        if k not in ("parent", "seed", "branch", "start", "end")}
    return dict(windows="box 1-96, can 97-192, 5 moving branches, 50 ms grid",
                static_definition="State drift between future 1 and 192; RGB drift between input and frame 192.",
                tracking_definition="20 Hz predicted vs tracked truth on jointly detected visible times, per-source mean.",
                events=events, static=static, rgb_tracking=tracking, horizons=horizons)
