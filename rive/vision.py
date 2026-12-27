import torch
from torch import nn
import torch.nn.functional as F
from .projection import calibration

G = 112


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(4), conv(48, 32), conv(32, 32))
        self.reduce = nn.Sequential(
            conv(32, 48, 3, 2),
            conv(48, 64),
            conv(64, 64, 3, 2),
            conv(64, 64),
            conv(64, 64),
        )
        self.ctx = nn.Sequential(conv(192, 64, 1), conv(64, 48))
        self.mix = nn.Sequential(conv(80, 64), conv(64, 48), conv(48, 48))
        self.out = nn.Conv2d(48, 4 + 32, 1)
        self.gate = nn.Sequential(nn.Linear(65, 32), nn.SiLU(), nn.Linear(32, 1))
        self.sem = nn.Sequential(
            nn.LayerNorm(3584), nn.Linear(3584, 128), nn.SiLU(), nn.LayerNorm(128)
        )
        self.prompt = nn.Parameter(torch.randn(1, 2, 128) * 0.1)
        self.pos = nn.Parameter(torch.randn(1, 12, 128) * 0.15)
        self.z = nn.Sequential(
            nn.LayerNorm(3072), nn.Linear(3072, 128), nn.LayerNorm(128)
        )
        self.att = nn.MultiheadAttention(128, 4, batch_first=True)
        self.read = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 32)
        )
        self.idkey = nn.Linear(32, 32)
        r, t, s = calibration()
        self.register_buffer("rot", r[0])
        self.register_buffer("cam", t[0])
        self.register_buffer("sc", s[0])
        g = torch.arange(G) + 0.5
        self.register_buffer("grid", torch.cartesian_prod(g, g).flip(1).contiguous())

    def encode(self, im):
        b, T = im.shape[:2]
        n = b * T
        inp = (im.reshape(n * 3, 448, 448, 3).float() - 127.5) / 64
        z = self.stem(inp.permute(0, 3, 1, 2))
        f = self.reduce(z).reshape(n, 192, 28, 28)
        f = F.interpolate(
            self.ctx(f), scale_factor=4, mode="bilinear", align_corners=False
        )
        out = (
            self.out(self.mix(torch.cat([z[::3], f], 1)))
            .float()
            .flatten(2)
            .transpose(1, 2)
        )
        score = out[..., 0] - 3.0
        key = F.normalize(out[..., 4:], dim=-1)
        uv = self.grid + out[..., 1:3]
        height = 0.8 + 0.08 * out[..., 3:4]
        with torch.autocast("cuda", enabled=False):
            ray = (
                torch.cat([(uv / G - 0.5) * self.sc, -torch.ones_like(height)], -1)
                @ self.rot.T
            )
            xyz = self.cam + ray * (
                (height - self.cam[2]) / ray[..., 2:].clamp_max(-0.1)
            )
        return [v.unflatten(0, (b, T)) for v in (score, key, xyz, uv)]

    def track(self, enc, idx=None):
        score, key, xyz, uv = enc
        b, T = score.shape[:2]
        a = score[:, 0].view(b, 1, G, G)
        if idx is None:
            peaks = a == F.max_pool2d(a, 3, 1, 1)
            idx = a.masked_fill(~peaks, -100).flatten(1).topk(8).indices
        valid = score[:, 0].gather(1, idx)
        anchor = key[:, 0].gather(1, idx[..., None].expand(-1, -1, 32))
        state = anchor
        coords = []
        logits = []
        rep = []
        for i in range(T):
            with torch.autocast("cuda", enabled=False):
                sim = F.normalize(0.65 * anchor + 0.35 * state, dim=-1) @ key[
                    :, i
                ].transpose(1, 2)
                logit = sim * 19 + score[:, i, None] * 1.25
                wt = logit.softmax(-1)
                coord = wt @ xyz[:, i]
                value = wt @ key[:, i]
            new = (
                self.gate(torch.cat([value, state, wt.amax(-1, keepdim=True)], -1))
                .float()
                .sigmoid()
            )
            state = F.normalize(state + new * (value - state), dim=-1)
            coords.append(coord)
            logits.append(logit)
            rep.append(state)
        return (
            torch.stack(coords, 1),
            torch.stack(logits, 1),
            anchor,
            valid,
            torch.stack(rep, 1),
        )

    def ground(self, anchor, lang, dit):
        b = lang.shape[0]
        x = self.sem(lang.flatten(0, 1).float()) + self.pos
        d = self.z(dit.flatten(0, 1).float())
        obs = torch.cat([x, d.mean(1, keepdim=True)], 1)
        q = self.prompt.expand(len(x), -1, -1)
        v = self.read(q + self.att(q, obs, obs, need_weights=False)[0]).float()
        k = self.idkey(anchor.detach()).float()
        with torch.autocast("cuda", enabled=False):
            return 12 * torch.einsum(
                "bsrd,bkd->bsrk",
                F.normalize(v.view(b, 3, 2, 32), dim=-1),
                F.normalize(k, dim=-1),
            )
