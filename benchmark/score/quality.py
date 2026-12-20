"""Image diagnostics for five moving controls on the even physical ticks."""
import numpy as np
from . import pixels as va
from .data import sha, digest, require
from .details import write_csv, write_json

TICKS = va.STEPS[1:]
PARTS = (("grip", 2), ("can", 1), ("box", 4))


def temporal(pred, truth, mask):
    """Movement-sensitive RGB differences and quiet-interior flash proxies."""
    # Difference of consecutive RGB errors (the truth's own temporal change cancels).
    err = pred.astype(np.int16) - truth
    jump = np.diff(err, axis=0)
    rgb_delta = np.abs(jump).mean(axis=-1, dtype=np.float32)
    result = {"delta_rgb_mae": float(rgb_delta.mean(dtype=np.float64))}
    result["moving_delta_rgb_mae"] = avg(rgb_delta, va.pool((mask[1:] > 0) & (mask[1:] < 5)))
    # Stable support is determined by GT only, never by the prediction.
    same = va.pool(mask) == (255 - va.pool(255 - mask))
    stable = same[:-2] & same[1:-1] & same[2:]
    stable &= (mask[:-2] == mask[1:-1]) & (mask[1:-1] == mask[2:])
    ref = va.luma(truth)
    quiet = np.abs(np.diff(ref, axis=0)) < 5
    stable &= quiet[:-1] & quiet[1:]
    de = np.diff(va.luma(pred) - ref, axis=0)
    reversal = ((de[:-1] >= 10) & (de[1:] <= -10)) | ((de[:-1] <= -10) & (de[1:] >= 10))
    dd = np.abs(de[1:] - de[:-1])
    # Chromatic differences remove the common shift of all three channels.
    chroma = (np.abs(jump[..., 0] - jump[..., 1]) + np.abs(jump[..., 2] - jump[..., 1])) * np.float32(.5)
    for part, label in PARTS:
        area = va.pool(mask[1:] == label)
        use = stable & (mask[1:-1] == label)
        result[part+"_delta_rgb_mae"] = avg(rgb_delta, area)
        result[part+"_delta_chroma_mae"] = avg(chroma, area)
        result[part+"_stable_dd"] = avg(dd, use)
        result[part+"_flash"] = avg(reversal, use)
        result[part+"_quiet_pixels"] = int(use.sum())
        result[part+"_flash_pixels"] = int((reversal & use).sum())
    return result


def avg(values, mask):
    return float(values[mask].mean(dtype=np.float64)) if mask.any() else None


def active_summary(boot, rows):
    keys = ["mse", "psnr_db", "rgb_mae", "delta_rgb_mae", "moving_delta_rgb_mae"]
    keys.extend(k+"_"+v for k in va.REGIONS for v in ("luma_mae", "rgb_mae", "miss"))
    keys.extend(k+"_"+v for k, _ in PARTS for v in ("delta_rgb_mae", "delta_chroma_mae", "stable_dd", "flash"))
    result = {k: boot.value(rows, k) for k in keys}
    mse = result["mse"]
    result["pooled_psnr_db"] = va.psnr(mse["mean"])
    result["pooled_psnr_ci95"] = [va.psnr(x) for x in reversed(mse["ci95"])] if mse["ci95"] else None
    result["clips"] = len(rows)
    result["support"] = {k: sum(r[k] for r in rows) for k in rows[0]
                         if k.endswith(("_pixels", "_missed", "_edges"))}
    return result


def load_truth(root, split, item, x0):
    src = root / split / item["file"]
    require(sha(src) == item["source"], "Unverified RGB or mask source")
    with np.load(src, allow_pickle=False) as f:
        # The two published manifests hash the integration state differently.
        initial = f["integration"] if split != "test" else f["integration"][1:]
        require(int(f["seed"]) == item["seed"] and digest(initial.tobytes()) == item["initial"],
                "Unexpected source or initial state")
        require(digest(f["a"].tobytes()) == item["actions"], "Action sequence mismatch")
        require(np.array_equal(f["frame_index"], np.arange(193)) and
                np.allclose(np.diff(f["sim_time"], axis=1), .05, atol=1e-9, rtol=0), "Wrong timebase")
        video = f["rgb"]
        require(video.shape == (6,193,128,128,3) and video.dtype == np.uint8
                and np.all(video[:,0] == x0), "Unexpected RGB shape or first frame")
        mask = f["mask"][:5, TICKS]
        truth = video[:5, TICKS]
        require(mask.shape == truth.shape[:-1] and mask.dtype == np.uint8, "Wrong masks")
    return truth, mask


def report(out, split, n, rows, boot):
    active = active_summary(boot, rows)
    summary = dict(task="RGB image diagnostics only. These metrics do not change the fixed branch scorer.",
        split=split, parents=n, branches=[0,1,2,3,4], frame_indices=TICKS.tolist(), hz=10,
        draws=10000, seed=17, unit="parent", frames=len(rows)*len(TICKS), active=active,
        intensity="Rounded RGB [0,255], same frame subset and the edge scorer as VAE active clips.",
        aggregation="Unweighted clip means except pooled PSNR via mean MSE. Empty masks and undefined values omitted; n in each metric. Zero MSE produces undefined finite PSNR.",
        regions="Truth mask dilated by one pixel. Missing edge means truth luma gradient >=30 with predicted 3x3 maximum <15. Rates are fractions.",
        delta="Mean absolute difference of adjacent RGB errors on the later frame's region. Chroma uses R-G and B-G errors. Both include effects of trajectory offsets.",
        quiet="3x3 neighborhood entirely in the same true object for three samples and both truth luma changes <5. No initial frame in any triplet.",
        stable_dd="Mean absolute second difference of prediction minus truth luminance on quiet triplets.",
        flash="Fraction of quiet triplets with opposite luma error increments both >=10 in magnitude. This is a 10 Hz proxy, not a perceptual judgment.")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"clips.csv", rows)
    write_json(out/"summary.json", summary)
