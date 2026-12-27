import torch
from torch import nn
import torch.nn.functional as F


def pack(o, v, s):
    b = len(o)
    u = o[..., :3]
    conf = o[..., 3]
    a = u.flatten(1, 2)
    dist = torch.cdist(a, a, compute_mode="donot_use_mm_for_euclid_dist").view(
        b, 64, 4, 16
    )
    ds, slot = (dist + 0.005 * (1 - conf[:, None])).min(-1)
    h = torch.arange(b, device=o.device)[:, None, None]
    m = torch.arange(4, device=o.device)
    q = o[h, m, slot]
    w = (0.05 + q[..., 3]) * (ds < 0.03)
    wn = w / w.sum(-1, keepdim=True).clamp_min(0.001)
    xyz = (wn[..., None] * q[..., :3]).sum(2)
    # Preserve frozen grounding vote as a residual prior.
    sim = torch.exp(-0.5 * (dist / 0.017) ** 2)
    prior = (sim * (o[..., 36] * conf.sqrt())[:, None]).amax(-1).sum(-1) + 0.045 * (
        sim * conf[:, None]
    ).amax(-1).sum(-1)
    feat = torch.cat(
        [
            (q[..., 4:36] * (ds < 0.03)[..., None]).flatten(2),
            w,
            xyz * 3,
            (v[h, m, slot].float() * wn[..., None]).sum(2) * 3,
        ],
        -1,
    )
    cos = (s[h, m, slot] * wn[..., None]).sum(2)
    return xyz, feat, prior, cos


def mlp(a, h, b):
    return nn.Sequential(
        nn.LayerNorm(a), nn.Linear(a, h), nn.SiLU(), nn.Dropout(0.08), nn.Linear(h, b)
    )


class Ground(nn.Module):
    def __init__(self):
        super().__init__()
        self.lang = nn.Sequential(nn.LayerNorm(3584), nn.Linear(3584, 96), nn.GELU())
        self.read = mlp(12 * 96, 192, 8)
        self.object = mlp(391, 160, 6)
        self.rel = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 3))
        self.semantic = mlp(8, 32, 1)

    def forward(self, l, x, prior, cos, sides):
        txt = self.read(self.lang(l.float()).flatten(1))
        obj = self.object(x)
        p = obj.softmax(-1)[..., :5]
        counts = (sides @ p[:, None]).permute(0, 2, 3, 1)
        rank = self.rel(counts)
        cls = txt[:, :5].log_softmax(-1)[:, None] + obj.log_softmax(-1)[..., :5]
        spatial = (
            rank.log_softmax(-1) + txt[:, None, None, 5:].log_softmax(-1)
        ).logsumexp(-1)
        scores = (
            (cls + spatial).logsumexp(-1)
            + 0.6 * prior
            + 0.2 * self.semantic(cos).squeeze(-1).tanh()
        )
        return scores, txt, obj, rank


from .paths import WEIGHTS

P = WEIGHTS / "grounding"
from .projection import project


class Select:
    def __init__(self):
        self.models = []
        for h in range(4):
            net = Ground()
            net.load_state_dict(
                torch.load(P / f"head{h}.pt", weights_only=True, map_location="cpu")
            )
            self.models.append(net.cuda().eval().requires_grad_(False))
        self.proj = torch.load(
            P / "projection.pt", map_location="cuda", weights_only=True
        )

    @torch.inference_mode()
    def forward_cache(self, obs, v, cos, l):
        xyz, x, prior, sem = pack(obs, v, cos)
        delta = (xyz[:, :, None, 0] - xyz[:, None, :, 0]) * 100
        near = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
        density = (near < 0.029).float().sum(-1).clamp_min(1)
        sides = (
            torch.stack([delta.sigmoid(), (-delta).sigmoid()], 1)
            * (near > 0.03).float()[:, None]
            / density[:, None, None]
        )
        scores = torch.stack([m(l, x, prior, sem, sides)[0] for m in self.models]).mean(
            0
        )
        ix = scores.argmax(-1)
        return xyz[torch.arange(len(obs)), ix], ix, scores

    @torch.inference_mode()
    def __call__(self, obs, vis, l):
        b = len(obs)
        uv = project(obs[..., :3].reshape(b, -1, 3).float().cpu())[0][:, 0].cuda()
        v = F.grid_sample(
            vis.float().transpose(1, 2).reshape(b, -1, 14, 14),
            uv.reshape(b, 4, 16, 2) * 2 - 1,
            align_corners=False,
        ).permute(0, 2, 3, 1)
        v = F.normalize(v.reshape(b, 4, 16, 2, 3584), dim=-1)
        sim = torch.einsum(
            "bmsld,blkd->bmslk", v, l[:, :8].float().reshape(b, 2, 4, 3584)
        ).flatten(-2)
        return self.forward_cache(obs, (v.flatten(-2) @ self.proj).half(), sim, l)
