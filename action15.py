"""Causal action Transformer and auxiliary trajectory supervision for latent video flow.

Use the released training tensors, visual calibration and deterministic prefix
features only. All MLP, attention and prediction weights start from scratch.
The caller adds the sibling packages gripfork and training to PYTHONPATH.
"""

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from gripfork import dynamics as prefix
from gripfork.vision import locate
from gripfork.weights import load


@lru_cache(maxsize=1)
def _visual():
    return load("visual.pt")


def _assemble(a, obs, scale, no_action):
    """CPU. The 19 visual channels retain unclipped object origins for decoding."""
    v = _visual()
    if no_action:
        # Time and first image only. Waiting, branch type, gripper switches and
        # action progress are unknown to this control, including initial dwell.
        b, t = a.shape[:2]
        f = torch.zeros(b, t, 196)
        clock = torch.arange(1, t + 1, dtype=torch.float32)
        f[..., 14] = clock / 100
        f[..., 15] = clock / 192
        for j, period in enumerate((12, 32, 96)):
            angle = (2 * math.pi / period) * clock
            f[..., 117 + 2*j] = angle.cos()
            f[..., 118 + 2*j] = angle.sin()
    else:
        f = prefix.features(a, obs, v, scale)
    f[..., 129:148] = ((obs - v["mu"]) / v["sigma"])[:, None] * 0.35
    return f


@torch.no_grad()
def prepare(no_action=False):
    """Train-only CPU preprocessing. Returns float32 features, q[t+1] and scales."""
    from training.train import training_tensors
    data = training_tensors()
    a, obs = data["a"], data["obs"]
    v = _visual()
    blocks, _, ticks, route = prefix.segments(a, v)
    scale = prefix.scale(blocks, ticks, route)
    f = torch.empty(*a.shape[:2], 196)
    for i in range(0, len(a), 64):
        sl = slice(i, i + 64)
        f[sl] = _assemble(a[sl], obs[sl], scale, no_action)
    if not torch.isfinite(f).all() or not torch.isfinite(scale).all():
        raise FloatingPointError("Invalid action features")
    return f, data["q"][:, 1:].contiguous(), scale


@torch.no_grad()
def features(x0, a, scale, no_action=False):
    """Infer from one uint8 RGB image and B sequences of normalized 7-D commands."""
    x0 = torch.as_tensor(x0, device="cpu")
    a = torch.as_tensor(a, device="cpu")
    scale = torch.as_tensor(scale, device="cpu")
    if x0.shape != (128, 128, 3) or x0.dtype != torch.uint8:
        raise ValueError("Expected x0 uint8[128,128,3]")
    if a.ndim != 3 or not len(a) or not 1 <= a.shape[1] <= 192 or a.shape[2] != 7:
        raise ValueError("Expected commands [B,1..192,7]")
    if a.dtype != torch.float32 or not torch.isfinite(a).all() or a.abs().max() > 1:
        raise ValueError("Commands must be float32 in [-1,1]")
    if scale.shape != (2, 2, 12) or not torch.isfinite(scale).all() or (scale[:, 1] <= 0).any():
        raise ValueError("Invalid train-only action scales")
    obs = locate(_visual(), x0[None]).expand(len(a), -1)
    return _assemble(a, obs, scale.float(), no_action)


class TemporalBlock(nn.Module):
    """Pre-normalized causal self-attention followed by a position-wise FFN."""

    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(112)
        self.qkv = nn.Linear(112, 3 * 128, bias=False)
        self.out = nn.Linear(128, 112)
        self.mlp = nn.Sequential(
            nn.LayerNorm(112), nn.Linear(112, 224), nn.SiLU(), nn.Linear(224, 112)
        )
        self.gain_attn = nn.Parameter(torch.full((112,), 0.025))
        self.gain_mlp = nn.Parameter(torch.full((112,), 0.025))

    def forward(self, h):
        b, t, _ = h.shape
        packed = self.qkv(self.pre(h)).view(b, t, 3, 4, 32)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        h = h + self.gain_attn * self.out(a.transpose(1, 2).reshape(b, t, 128))
        return h + self.gain_mlp * self.mlp(h)


class ActionNet(nn.Module):
    """One contextual 112-D condition per control step plus 37 auxiliary states."""

    def __init__(self):
        super().__init__()
        for name in ("mu", "sigma", "center", "std", "objscale"):
            self.register_buffer(name, _visual()[name].clone())
        self.register_buffer("robot_weight", torch.tensor(
            [1., 1., 1., 1., .25, .25, .12, .15, .12, .12, .12, .12, .12, .32, .32]
        ))
        self.project = nn.Sequential(nn.Linear(196, 144), nn.SiLU(), nn.Linear(144, 112), nn.SiLU())
        self.fusion = nn.Sequential(nn.Linear(308, 144), nn.SiLU(), nn.Linear(144, 112), nn.SiLU())
        self.temporal = nn.Sequential(TemporalBlock(), TemporalBlock())
        self.arm = nn.Sequential(nn.Linear(112, 80), nn.SiLU(), nn.Linear(80, 15))
        self.mix = nn.Sequential(nn.Linear(112, 96), nn.SiLU(), nn.Linear(96, 48))
        self.event = nn.Linear(112, 12)

    def origin(self, features):
        obs = features[:, 0, 129:148].float() * (self.sigma / .35) + self.mu
        return prefix.objref(obs)[:, None]

    def encode(self, features):
        h = self.project(features)
        h = h + self.fusion(torch.cat((features, h), dim=-1))
        # Prefix statistics supply causal elapsed-time and periodic encodings.
        return self.temporal(h)

    def _heads(self, features):
        h = self.encode(features)
        shape = features.shape[:2]
        mix = self.mix(h).float().reshape(*shape, 2, 2, 12)
        direct = self.event(h).float().reshape(*shape, 2, 6)
        return h.float(), self.arm(h).float(), mix[..., :5], mix[..., 5:11], mix[..., 11], direct

    def forward(self, features):
        h, arm, pose, logits, gate, direct = self._heads(features)
        weight = F.softmax(gate / .03, dim=-1).unsqueeze(-1)
        motion = (weight * pose).sum(-2) * self.objscale + self.origin(features)
        prob = .5 * (direct.sigmoid() + (weight * logits.sigmoid()).sum(-2))
        q = prefix.unpack(motion, arm * self.std + self.center, prob)
        return h, q

    def objective(self, features, target):
        """Full-sequence supervision. Velocities never cross trajectory boundaries."""
        _, arm, pose, logits, gate, direct = self._heads(features)
        robot = (prefix.robot(target) - self.center) / self.std
        motion = (prefix.state(target) - self.origin(features)) / self.objscale
        flags = target[..., 25:].reshape(*target.shape[:2], 6, 2).transpose(-1, -2)
        da, dx = arm - robot, pose - motion.unsqueeze(-2)

        def smooth(err, eps=.04):
            return (err.square() + eps * eps).sqrt() - eps

        def velocity(err):
            diff = smooth(err[:, 1:] - err[:, :-1], .02)
            return .5 * (torch.cat([diff[:, :1], diff], 1) + torch.cat([diff, diff[:, -1:]], 1))

        cost_arm = ((smooth(da) + .45 * velocity(da)) * self.robot_weight).sum(-1).mean()
        ce = F.binary_cross_entropy_with_logits(
            logits, flags.unsqueeze(-2).expand_as(logits), reduction="none"
        ).sum(-1)
        costs = 5 * smooth(dx).sum(-1) + .5 * ce + velocity(dx).sum(-1)
        cost_obj = -torch.logsumexp(F.log_softmax(gate, dim=-1) - costs, dim=-1).mean()
        cost_event = F.binary_cross_entropy_with_logits(direct, flags)
        loss = cost_arm + cost_obj + 2 * cost_event
        return loss, (cost_arm, cost_obj, cost_event)


def fit(out, device, steps=4000, *, batch=32, no_action=False, seed=17, batch_seed=831):
    """Train a fresh causal encoder. Each example is a complete 192-step trajectory."""
    if steps < 1 or batch < 1:
        raise ValueError("Positive steps and batch required")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "action.pt"
    log = out / "action.json"
    if dest.exists() or log.exists():
        raise FileExistsError("Action checkpoint exists. Select a new output directory.")
    device = torch.device(device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    started = time.perf_counter()
    f, target, scale = prepare(no_action=no_action)
    f, target = f.to(device), target.to(device)
    net = ActionNet().to(device).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.004, fused=gpu)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00009)
    rng = torch.Generator(device=device).manual_seed(batch_seed)
    if gpu:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    history = []
    config = dict(steps=steps, batch=batch, seed=seed, batch_seed=batch_seed, no_action=no_action,
                  device=str(device), bf16=gpu, torch=str(torch.__version__), seconds_init=start-started,
                  parameters=sum(p.numel() for p in net.parameters()), history=history)
    print("action_start", json.dumps(config), flush=True)
    for step in range(1, steps + 1):
        rows = torch.randint(len(f), (batch,), device=device, generator=rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=gpu, dtype=torch.bfloat16):
            loss, components = net.objective(f[rows], target[rows])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 4)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 200 == 0 or step == steps:
            metrics = torch.stack((loss, *components, norm)).detach().cpu().tolist()
            if not all(math.isfinite(x) for x in metrics):
                raise FloatingPointError(f"Nonfinite action training at step {step}")
            elapsed = time.perf_counter() - start
            item = dict(zip(("loss", "robot", "objects", "events", "grad"), metrics))
            item.update(step=step, seconds=elapsed, frames_s=step * batch * f.size(1) / elapsed,
                        peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20 if gpu else None)
            history.append(item)
            print("action", json.dumps(item), flush=True)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    with dest.open("xb") as stream:
        torch.save(dict(model=state, scale=scale, no_action=no_action), stream)
    config.update(sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    log.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return net.eval(), scale
