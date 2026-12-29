import numpy as np, torch
from torch import nn
import torch.nn.functional as F
import kinematics as kin


def attend(q, k, v):
    def split(t):
        return t.unflatten(-1, (4, 64)).transpose(1, 2)

    return (
        F.scaled_dot_product_attention(split(q), split(k), split(v))
        .transpose(1, 2)
        .flatten(-2)
    )


class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.selfq = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 768))
        self.selfout = nn.Linear(256, 256)
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
        self.out = nn.Linear(256, 256)
        self.norm = nn.LayerNorm(256)
        self.route = nn.Linear(256, 4)
        self.up = nn.Linear(256, 5 * 384)
        self.down = nn.Linear(5 * 384, 256, bias=False)
        self.record = False

    def forward(self, x, kv):
        x = x + 0.32 * self.selfout(attend(*self.selfq(x).chunk(3, -1)))
        x = x + 0.45 * self.out(attend(self.query(x), *kv.chunk(2, -1)))
        u = self.norm(x)
        p = self.route(u).float().softmax(-1)
        y = F.silu(self.up(u)).unflatten(-1, (5, 384))
        if self.record:
            self.last = p.detach()
        mix = F.pad(p, (1, 0), value=1.0).unsqueeze(-1)
        return (
            x + 0.45 * self.down((y * mix.to(y.dtype)).flatten(-2)),
            p,
            y[:, :, 1:].mean(1),
        )


def proprio(q):
    p, r = kin.fk(q)
    return np.concatenate(
        [q, ((p - [0, -0.15, 0.85]) * 5).reshape(-1, 6), r.reshape(-1, 18)], 1
    ).astype("f")


def mlp(i, o):
    return nn.Sequential(
        nn.Linear(i, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, o)
    )


scale = np.array([0.18, 0.18, 0.18, 1, 1, 1, 1], "f")


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Parameter(torch.randn(16, 256) * 0.35)
        self.anchor = nn.Parameter(torch.randn(16, 256) * 0.07)
        self.blocks = nn.ModuleList(Routed() for _ in range(3))
        self.lang = nn.Sequential(
            nn.Linear(10752, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 256)
        )
        self.obj = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 256))
        self.geometry = mlp(54, 256)
        self.sense = mlp(38, 256)
        self.rel = mlp(9, 256)
        self.kv = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1536))
        self.seed = nn.Linear(256, 4096)
        self.write = nn.LayerNorm(256)
        self.done = mlp(256 + 38, 1)
        self.read = mlp(256 * 3, 256)

        self.raw = nn.Sequential(nn.LayerNorm(3072), nn.Linear(3072, 1536, bias=False))
        self.pos = nn.Parameter(torch.randn(1, 1, 588, 1536) * 0.06)
        self.action = nn.Sequential(
            nn.Linear(303, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 112),
        )
        self.phys = mlp(640, 8)
        self.future = mlp(640, 24)
