"""Action-prefix statistics, causal visual relations and two-object dynamics."""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad


def offsets(x, dt):
    return x[:, (torch.arange(x.size(1)) - dt).clamp(min=0)]


def prefix(a):
    n, t = a.shape[:2]
    u = a.cumsum(1)
    age = (a[..., :6].square().sum(2, keepdim=True) > 1e-7).float().cummax(1).values.cumsum(1)
    clock = torch.arange(1, t + 1).float()[None, :, None].expand(n, -1, -1)
    grip = a[..., 6:7]
    change = (grip - offsets(grip, 1)).abs() / 2
    last = (clock * change).cummax(1).values
    since = (clock - last) * (last > 0).float()
    q = [
        a,
        u / 12,
        age / 100,
        clock / 192,
        change.cumsum(1) / 4,
        since.clamp(max=30) / 16,
        ((grip + 1) * 0.5).cumsum(1) / 60,
    ]
    for lag in [1, 3, 8, 16, 32, 64, 96]:
        q.extend([offsets(a, lag), (u - offsets(u, lag)) / min(lag, 12)])
    for elapsed in [age, since]:
        for d in [12.0, 32.0, 96.0]:
            q.extend([torch.cos(elapsed * (np.pi * 2 / d)), torch.sin(elapsed * (np.pi * 2 / d))])
    return torch.cat(q, -1).clamp(-4, 4)


def visible(v, obs):
    return ((obs - v["mu"]) / v["sigma"]).clamp(-3, 3)


class Dynamics(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(dim, 144), nn.SiLU(), nn.Linear(144, 112), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Linear(112 + dim, 144), nn.SiLU(), nn.Linear(144, 112), nn.SiLU()
        )
        self.robot = nn.Sequential(nn.Linear(112, 80), nn.SiLU(), nn.Linear(80, 15))
        self.objects = nn.Sequential(nn.Linear(112, 96), nn.SiLU(), nn.Linear(96, 2 * 2 * 12))
        self.events = nn.Linear(112, 12)

    def forward(self, x):
        h = self.stem(x)
        h = h + self.fuse(torch.cat([x, h], -1))
        raw = self.objects(h).reshape(*h.shape[:-1], 2, 2, 12)
        return (
            self.robot(h),
            raw[..., :5],
            raw[..., 5:11],
            raw[..., 11],
            self.events(h).reshape(*h.shape[:-1], 2, 6),
        )


def objref(obs):
    return torch.cat([obs[:, :4].reshape(-1, 2, 2), obs[:, 10:16].reshape(-1, 2, 3)], -1)


def state(q):
    return torch.cat(
        [q[..., 13:17].reshape(*q.shape[:-1], 2, 2), q[..., 17:23].reshape(*q.shape[:-1], 2, 3)], -1
    )


def robot(q):
    return torch.cat([q[..., :13], q[..., 23:25]], -1)


def unpack(motion, arm, prob):
    return torch.cat(
        [
            arm[..., :13],
            motion[..., :2].flatten(-2),
            motion[..., 2:].flatten(-2),
            arm[..., 13:15],
            prob.transpose(-1, -2).flatten(-2),
        ],
        -1,
    )


def compact(a):
    # Preserve changes of the grip, including grip-only commands. Fold neutral open
    # waits into elapsed index. No zero-grip vector interpreted as a physical hold.
    opened = a[..., 6] < 0
    wait = (a[..., :6] == 0).all(2) & opened & torch.cat([opened[:, :1], opened[:, :-1]], 1)
    live = (~wait).long()
    t = live.cumsum(1)
    b = torch.zeros(len(a), a.shape[1] + 1, 7)
    b[:, 0] = a[:, 0]
    i, j = torch.where(~wait)
    b[i, t[i, j]] = a[i, j]
    return b[:, 1:], t


def descriptor(b):
    n = b.shape[1]
    if n < 108:
        b = torch.nn.functional.pad(b, (0, 0, 0, 108 - n))
    return torch.cat([b[:, :12, :2].flatten(1), b[:, 96:108, :2].flatten(1)], 1)


def relation(b, t, obs, teacher):
    u = descriptor(b)
    ix = ((u[:, None, :24] - teacher["centers"][None]).square().sum(-1)).argmin(-1)
    rel = torch.zeros(*t.shape, 12)
    for r, stop in enumerate((24, 48)):
        # Position estimates become available only after the corresponding prefix.
        layers = teacher["affine"][r]
        x0, w, y0, score = [torch.stack(items)[ix] for items in zip(*layers)]
        goal = (u[:, :stop] - x0)[:, None].bmm(w).squeeze(1) + y0
        z = ((obs[:, :4] - goal) * score / torch.tensor([2.4, 0.95, 2.4, 0.95])).clamp(-3, 3)
        feats = torch.cat([z, z.abs(), score], 1)
        rel = torch.where((t >= (12 if r == 0 else 108))[..., None], feats[:, None], rel)
    return rel


BLOCKS = (
    (0, 12, 0, 2),
    (23, 44, 6, 7),
    (38, 65, 0, 2),
    (72, 81, 0, 2),
    (81, 96, 0, 2),
    (96, 108, 0, 2),
    (119, 140, 6, 7),
)


def project(b, teacher):
    start = b[:, :12, :2].flatten(1)
    return ((start[:, None] - teacher["centers"][None]).square().sum(-1)).argmin(-1)


def segments(a, v):
    b, t = compact(a)
    if b.size(1) < 140:
        b = pad(b, (0, 0, 0, 140 - b.size(1)))
    route = project(b, v["teacher"])
    values = []
    ticks = []
    for i, j, l, r in BLOCKS:
        values.append(b[:, i:j, l:r].mean(1))
        ticks.extend([j] * (r - l))
    return torch.cat(values, 1), torch.tensor(ticks), t, route


def scale(data, t, route):
    active = t[:, -1] >= 140
    parts = []
    for j in range(2):
        u = data[active & (route == j)]
        parts.append(torch.stack([u.mean(0), u.std(0).clamp(min=0.013)]))
    return torch.stack(parts)


def features(a, obs, v, sc):
    """The training and inference paths use the same 196 features."""
    b, t = compact(a)
    u = prefix(b)
    p = torch.cat([prefix(a[:, :1]), u], 1)[torch.arange(len(a))[:, None], t]
    z = visible(v, obs)
    rel = relation(b, t, obs, v["teacher"])
    base = torch.cat([p, z[:, None].expand(-1, a.size(1), -1) * 0.35, rel * 0.72], -1)
    data, ticks, t, route = segments(a, v)
    norm = ((data - sc[route, 0]) / sc[route, 1]).clamp(-3, 3)
    history = norm[:, None] * (t[:, :, None] >= ticks).float()
    # The frozen network reserves 24 channels for an unused pose estimate.
    padding = history.new_zeros((*t.shape, 24))
    return torch.cat([base, history * 0.75, padding], 2)
