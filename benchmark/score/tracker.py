"""Run the frozen RGB detector without access to actions or predicted states."""
from pathlib import Path

import numpy as np
import torch

from .data import require, sha
from .net import NAMES, detector, shrink, decode


class Tracker:
    def __init__(self, settings):
        path = Path(__file__).with_name("landmarks.npz")
        require(sha(path) == settings["weights"], "Invalid landmark weights")
        require(tuple(settings["channels"]) == NAMES, "Wrong landmark channel order")
        self.threshold = np.asarray(settings["confidence"], np.float32)
        with torch.random.fork_rng(devices=[]):
            self.model = detector()
        with np.load(path, allow_pickle=False) as f:
            self.model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, rgb):
        # Keep the original dense frame order and 64-image minibatches.
        images = rgb.reshape(-1, 128, 128, 3)
        points = np.empty((len(images), 6, 2), np.float32)
        for start in range(0, len(images), 64):
            sl = slice(start, start + 64)
            x = shrink(np.ascontiguousarray(images[sl]))
            xy, confidence = decode(self.model((x.float() / 255.0 - .35) * 4))
            points[sl] = xy.numpy()
            points[sl][confidence.numpy() < self.threshold] = np.nan
        # q and the benchmark reference start at the first future frame.
        return points.reshape(6, 193, 6, 2)[:, 1:, :2]
