"""Frozen first-frame RGB regressor and soft spatial moments."""

import torch


def visual_input(x):
    return x.float().reshape(-1, 49152) / 255.0


def observe(v, x):
    pix = visual_input(x)
    return torch.cat([(pix - u) @ w + b for u, w, b in v["layers"]], -1)


def design(x, layer):
    y1, y2, x1, x2 = layer["bounds"]
    rgb = x[:, y1:y2, x1:x2].float() / 255
    grid = layer["grid"][None].expand(len(x), -1, -1, -1)
    z = torch.cat([rgb * 4 - 1.4, grid * 0.05, torch.ones_like(rgb[..., :1])], -1)
    return torch.cat([z, (z @ layer["W"]).relu()], -1)


def moments(x, layer):
    w = ((design(x, layer) @ layer["cls"] - 0.22) / 0.56).clamp(0, 1)
    g = layer["grid"]
    p = w / w.sum((1, 2), keepdim=True).clamp(min=1)
    m = (p[..., None] * g).sum((1, 2))
    c = g - m[:, None, None]
    v = (p[..., None] * torch.cat([c.square(), c[..., :1] * c[..., 1:]], -1)).sum((1, 2))
    return torch.cat([m, v * 0.15, w.mean((1, 2))[:, None] * 3], -1)


def locate(v, x):
    y = observe(v, x)
    if "local" in v:
        for j, layer in enumerate(v["local"]):
            z = torch.cat([moments(u, layer) for u in x.split(8)])
            y[:, [2 * j, 2 * j + 1, 10 + 3 * j, 11 + 3 * j, 12 + 3 * j]] = (
                z - layer["mean"]
            ) @ layer["beta"] + layer["bias"]
    return y
