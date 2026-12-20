"""Projection onto the initial can footprint in unobstructed true-lift frames."""
import numpy as np
from .data import sha, digest, require
from .details import write_csv, write_json

TICKS = np.arange(98, 193, 2)
METRICS = ("alpha", "alpha_clipped", "texture_alpha", "rgb_mae")
WINDOWS = ("lifting", "post_lift", "released", "in_basket")
PROTOCOL = dict(
    version="ghost16-1",
    branches="Active branches 0..4. Static branch 5 is a negative control.",
    ticks=TICKS.tolist(),
    roi="Entire visible blue can at frame zero, mask label 1. Fixed throughout.",
    support="GT lift = grasp AND can Z exceeds initial Z by >20 mm. All pixels of "
            "ROI dilated by one (3x3) must have GT mask 0, i.e. bare background at "
            "the original table location, throughout scoring. No predicted filters.",
    windows=dict(lifting="Primary. True lift at the current tick.",
                 post_lift="From first true lift in physical steps 97..192 through the end, "
                           "including the lifting, transport, release and landing.",
                 released="post_lift ticks with no current true grasp.",
                 in_basket="released ticks with true inside label. No stability requirement."),
    alpha="Per-frame least squares dot(pred-gt, initial-gt) / ||initial-gt||^2 "
          "on all ROI pixels and RGB channels. The primary alpha is signed and unclipped. "
          "0 for perfect truth, 1 for unchanged frame. Not a pixel fraction.",
    alpha_clipped="Mean of per-frame alpha clipped to [0,1].",
    texture_alpha="Same as alpha after subtracting each residual's per-channel "
                  "spatial mean within the ROI. Insensitive to uniform color bias.",
    rgb_mae="Mean absolute RGB error per channel on the ROI, byte scale 0..255.",
    predicted_lift="Additional subset only. Blue-can lift peak >=0.5 at physical "
                   "steps 97..192 in event channel q[...,29], following GripFork. "
                   "No requirement that its predicted onset match the true time.",
    aggregation="Equal frames within a clip, equal clips within a metric. "
                "Resample all starting scenes jointly with their branches 10000 times, "
                "seed 17. Percentile 95% CI excludes draws with no eligible clips. "
                "parents.csv includes every scene, including no eligible clips.",
    limitation="A missed motion can leave the actual predicted can in the ROI. "
               "The coefficient is a proxy for persistence, not proof of duplicate cans. "
               "A changed background or another misplaced object can bias it.")


def load_reference(root, split, item, x0):
    path = root / split / item["file"]
    require(sha(path) == item["source"], "Changed reference")
    with np.load(path, allow_pickle=False) as f:
        state = f["integration"] if split != "test" else f["integration"][1:]
        require(int(f["seed"]) == item["seed"] and digest(state.tobytes()) == item["initial"]
                and digest(f["a"].tobytes()) == item["actions"], "Wrong branch source")
        require(np.array_equal(f["frame_index"], np.arange(193))
                and np.allclose(np.diff(f["sim_time"], axis=1), .05, rtol=0, atol=1e-9),
                "Unexpected timeline")
        mask = f["mask"]
        require(mask.shape == (6,193,128,128) and mask.dtype == np.uint8
                and np.all(mask[:, 0] == mask[0, 0]), "Expected shared initial mask")
        roi = mask[0, 0] == 1
        require(roi.sum() >= 10 and np.array_equal((mask == 1).sum((2,3)), f["visible_pixels"][...,0]),
                "Incorrect can mask or no initial visibility")
        rgb = f["rgb"]
        require(rgb.shape == (6,193,128,128,3) and rgb.dtype == np.uint8
                and np.all(rgb[:, 0] == x0), "Mismatched initial RGB")
        z = f["obj"][:, :, 0, 2]
        lift = f["lift"][:, :, 0].astype(bool)
        grasp = f["grasp"][:, :, 0].astype(bool)
        inside = f["inside"][:, :, 0].astype(bool)
        require(np.array_equal(lift, grasp & (z-z[:, :1] > .02)),
                "Can lift disagrees with grasp and height")
        # Only keep crops after verifying the full archive. Check the one-pixel
        # guard band for occlusion but never use it in the RGB projection.
        padded = np.pad(roi, 1)
        guard = np.logical_or.reduce([padded[i:i+128,j:j+128] for i in range(3) for j in range(3)])
        clear = (mask[:, :, guard][:, TICKS] == 0).all(-1)
        gt = rgb[:, :, roi][:, TICKS].astype(np.float64)
    # 20 Hz event before 10 Hz sampling also catches a lift on an odd tick.
    post = np.logical_or.accumulate(lift[:, 97:], axis=1)[:, TICKS-97]
    released = post & ~grasp[:, TICKS]
    periods = dict(lifting=lift[:, TICKS], post_lift=post, released=released,
                   in_basket=released & inside[:, TICKS])
    return roi, gt, lift, clear, periods


def project(y, gt, x0):
    """Each input is [frame, pixel, RGB], except the shared initial [pixel, RGB]."""
    d, r = x0 - gt, y - gt
    def coefficient(a, b):
        denom = (a*a).sum((1, 2))
        require(np.all(denom > 0), "Undefined projection on a constant footprint")
        return (a*b).sum((1, 2))/denom
    alpha = coefficient(d, r)
    texture = coefficient(d - d.mean(1, keepdims=True), r - r.mean(1, keepdims=True))
    return dict(alpha=alpha, alpha_clipped=alpha.clip(0, 1), texture_alpha=texture,
                rgb_mae=np.abs(r).mean((1, 2)))


def controls(gt, x0):
    """Known answers on exactly the same real masks and true eligible timestamps."""
    rows = {}
    for mode, weight in (("truth", 0.), ("half", .5), ("copy", 1.)):
        value = project((1-weight)*gt + weight*x0, gt, x0)
        for key in ("alpha", "alpha_clipped", "texture_alpha"):
            require(np.allclose(value[key], weight, atol=1e-10, rtol=0), "Projection control failed")
        rows[mode+"_alpha"] = float(value["alpha"].mean())
        rows[mode+"_rgb_mae"] = float(value["rgb_mae"].mean())
    require(rows["truth_rgb_mae"] == 0 and rows["half_rgb_mae"] == rows["copy_rgb_mae"]/2,
            "Reference RGB control failed")
    return rows


def one_parent(root, split, index, item, initial, q, video, clips, frames):
    roi, gt, lift, clear, periods = load_reference(root, split, item, initial)
    support = {k: period & clear for k, period in periods.items()}
    require(not lift[5].any() and not support["post_lift"][5].any(), "Static control lifted")
    x0 = initial[roi].astype(np.float64)
    pred_peaks = q[:, 96:, 29].max(1)
    control_keys = [mode+"_"+metric for mode in ("truth","half","copy") for metric in ("alpha","rgb_mae")]
    for branch in range(6):
        base = dict(parent=index, seed=item["seed"], branch=branch)
        gt_lift = bool(lift[branch, 97:].any())
        peak = float(pred_peaks[branch])
        for window in WINDOWS:
            use = support[window][branch]
            require(gt_lift or not use.any(), "No-lift clip included")
            status = ("static" if branch == 5 else "no_lift" if not gt_lift else
                      "no_window" if not periods[window][branch].any() else
                      "occluded" if not use.any() else "eligible")
            row = dict(**base, window=window, status=status, gt_lift=int(gt_lift), pred_lift=int(peak >= .5),
                       peak=peak, pixels=int(roi.sum()), window_ticks=int(periods[window][branch].sum()),
                       clear_ticks=int(clear[branch].sum()), frames=int(use.sum()))
            row.update(dict.fromkeys((*METRICS, *control_keys)))
            if use.any():
                ticks = TICKS[use]
                truth = gt[branch, use]
                y = video[branch][:, roi][ticks].astype(np.float64)
                value = project(y, truth, x0)
                row.update({k: float(v.mean()) for k,v in value.items()})
                row.update(controls(truth, x0))
                if window == "post_lift":
                    for i, tick in enumerate(ticks):
                        frames.append(dict(**base, tick=int(tick), pixels=row["pixels"],
                            **{k: int(support[k][branch,use][i]) for k in WINDOWS},
                            **{k: float(v[i]) for k,v in value.items()}))
            clips.append(row)


def combine(rows, boot):
    return dict(clips=len(rows), parents=len({r["parent"] for r in rows}),
                frames=sum(r["frames"] for r in rows),
                pixels=sum(r["frames"]*r["pixels"] for r in rows),
                **{key: boot.value(rows, key) for key in METRICS})


def summarize(window, clips, n, boot):
    clips = [r for r in clips if r["window"] == window]
    active = [r for r in clips if r["branch"] < 5]
    main = [r for r in active if r["frames"]]
    hit = [r for r in main if r["pred_lift"]]
    missed = [r for r in main if not r["pred_lift"]]
    static = [r for r in clips if r["branch"] == 5]
    negative = [r for r in active if not r["gt_lift"]]
    require(len(active) == 5*n and len(static) == n, "Incomplete sample")
    negatives = dict(no_lift_clips=len(negative), no_lift_clear_ticks=sum(r["clear_ticks"] for r in negative),
                     no_lift_scored_ticks=sum(r["frames"] for r in negative),
                     static_clips=len(static), static_scored_ticks=sum(r["frames"] for r in static))
    controls_summary = {mode: {key: boot.value(main, mode+"_"+key) for key in ("alpha", "rgb_mae")}
                        for mode in ("truth", "half", "copy")}
    parents = []
    for i in range(n):
        group = [r for r in active if r["parent"] == i]
        row = dict(parent=i, seed=group[0]["seed"], window=window,
                   gt_lift_clips=sum(r["gt_lift"] for r in group))
        for key, subset in (("all", main), ("hit", hit), ("missed", missed)):
            selected = [r for r in subset if r["parent"] == i]
            row[key+"_clips"] = len(selected)
            row[key+"_frames"] = sum(r["frames"] for r in selected)
            for metric in METRICS:
                row[key+"_"+metric] = float(np.mean([r[metric] for r in selected])) if selected else None
        parents.append(row)
    summary = dict(window=window, parents=n, active=len(active), gt_lift=sum(r["gt_lift"] for r in active),
                   window_ticks=sum(r["window_ticks"] for r in active),
                   no_window=sum(r["status"] == "no_window" for r in active),
                   occluded=sum(r["status"] == "occluded" for r in active),
                   main=combine(main, boot), correct_lift=combine(hit, boot),
                   missed_lift=combine(missed, boot), negative_controls=negatives,
                   image_controls=controls_summary)
    return summary, parents


def report(out, split, n, clips, frames, boot):
    summary, parents = summarize("lifting", clips, n, boot)
    summary.update(split=split, protocol=PROTOCOL)
    for window in WINDOWS[1:]:
        summary[window], details = summarize(window, clips, n, boot)
        parents.extend(details)
    require(len(frames) == summary["post_lift"]["main"]["frames"], "Missing frame rows")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"summary.json", summary)
    for name, rows in (("parents", parents), ("clips", clips), ("frames", frames)):
        if rows:
            write_csv(out/(name+".csv"), rows)
