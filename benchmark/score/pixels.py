"""Per-branch reference image statistics at 10 Hz."""
import math

import numpy as np
from .data import require

STEPS = np.arange(0, 193, 2)
LATE = STEPS >= 98
REGIONS = ("moving", "arm", "grip", "can", "box")


def pool(a):
    """Framewise 3x3 maximum, with one-pixel edge padding."""
    v = a.copy()
    np.maximum(v[:, 1:], a[:, :-1], out=v[:, 1:])
    np.maximum(v[:, :-1], a[:, 1:], out=v[:, :-1])
    w = v.copy()
    np.maximum(w[:, :, 1:], v[:, :, :-1], out=w[:, :, 1:])
    np.maximum(w[:, :, :-1], v[:, :, 1:], out=w[:, :, :-1])
    return w


def luma(a):
    return a[..., 0]*np.float32(.299) + a[..., 1]*np.float32(.587) + a[..., 2]*np.float32(.114)


def gradient(a):
    y = a[:, 1:, 1:]
    return np.hypot(y-a[:, 1:, :-1], y-a[:, :-1, 1:])


def psnr(mse):
    return float(10 * math.log10(255.**2 / mse)) if mse > 0 else None


def quality(y, ref, mask):
    """Scored samples only. Pixel metrics refer to the same rounded bytes as tracking."""
    require(y.shape == ref.shape and y.shape[:-1] == mask.shape, "Image/mask mismatch")
    err = y.astype(np.float32)-ref
    mse = float(np.mean(err**2, dtype=np.float64))
    color_error = np.abs(err).mean(-1)
    yp, yt = luma(y), luma(ref)
    luma_error = np.abs(yp-yt)
    edges = gradient(yt) >= 30
    miss = edges & (pool(gradient(yp)) < 15)
    stats = dict(mse=mse, psnr_db=psnr(mse), rgb_mae=float(color_error.mean(dtype=np.float64)))
    masks = ((mask > 0) & (mask < 5), mask == 3, mask == 2, mask == 1, mask == 4)
    for label, area in zip(REGIONS, masks):
        use = pool(area)
        n = int(use.sum())
        w = use[:, 1:, 1:]
        edge_n, missed = int((edges & w).sum()), int((miss & w).sum())
        stats[label+"_pixels"] = n
        stats[label+"_rgb_mae"] = float(color_error[use].mean(dtype=np.float64)) if n else None
        stats[label+"_luma_mae"] = float(luma_error[use].mean()) if n else None
        stats[label+"_edges"] = edge_n
        stats[label+"_missed"] = missed
        stats[label+"_miss"] = missed / edge_n if edge_n else None
    return stats
