import numpy as np, torch
from torch import nn


class Fine(nn.Module):
    def __init__(self, means):
        super().__init__()
        self.register_buffer("base", means)

        def conv(a, b, s=1):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
            )

        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(12, 32),
            conv(32, 48, 2),
            conv(48, 48),
            conv(48, 64, 2),
            conv(64, 64),
            conv(64, 96, 2),
            conv(96, 96),
            conv(96, 32, 2),
            nn.Flatten(),
            nn.Linear(512, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.pose = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 9))
        self.fine = nn.Sequential(
            nn.Linear(3 * 192 + 9, 192),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def forward(self, im):
        b, t = im.shape[:2]
        x = im.flatten(0, 1).permute(0, 3, 1, 2).float() / 64 - 2
        if self.training:
            x = (
                x * (1 + torch.randn(len(x), 1, 1, 1, device=x.device) * 0.055)
                + torch.randn(len(x), 3, 1, 1, device=x.device) * 0.07
            )
        f = self.encoder(x).view(b, t, 192)
        p = self.pose(f).float()
        rel = self.base[:t] + p[:, :, :3] * 8
        # Strictly causal: only the three approach frames. Retreat is an auxiliary label.
        feat = torch.cat([f[:, :3].flatten(1), p[:, :3, :3].reshape(b, 9)], -1)
        out = rel[:, 2] + 4 * self.fine(feat).float()
        return out, rel, p[:, :, 3:]


"""Near-grasp refinement is opt-in. The deployed stack path remains untouched."""


def correct(candidates, tip_estimate=None):
    if tip_estimate is None:
        return candidates
    # arrays (..., members, slots, channels). Match exactly one track per member,
    # retaining the original ID, language scores and confidence.
    out = candidates.copy()
    center = np.asarray(tip_estimate)[..., None, None, :]
    d = np.linalg.norm(candidates[..., :3] - center, axis=-1)
    ix = d.argmin(axis=-1, keepdims=True)
    gate = (np.arange(d.shape[-1]) == ix) & (d <= 0.035)
    out[..., :3] += np.where(gate[..., None], 0.97 * (center - out[..., :3]), 0.0)
    return out


from paths import WEIGHTS
from kinematics import fk

P = WEIGHTS / "wrist"


class WristRefiner:
    def __init__(self, device="cuda"):
        self.device = device
        self.models = []
        for i in range(4):
            weights = torch.load(
                P / f"fine{i}.pt", map_location="cpu", weights_only=True
            )
            m = Fine(torch.zeros_like(weights["base"]))
            m.load_state_dict(weights, strict=True)
            self.models.append(m.eval().to(device))

    @torch.inference_mode()
    def local_mm(self, wrist):
        x = torch.as_tensor(wrist, device=self.device, dtype=torch.uint8)
        assert tuple(x.shape[1:]) == (3, 128, 128, 3)
        return torch.stack([m(x)[0] for m in self.models]).mean(0).cpu().numpy()

    def preclose(self, bank, rgb, joints):
        # Only classify_objects_by_language at the last approach frame.
        # Batch x time (approach,near,preclose) x camera (main,left,right) x H x W x RGB.
        import cv2

        n = len(rgb)
        assert rgb.shape[:3] == (n, 3, 3) and joints.shape == (n, 3, 14)
        a = (
            np.linalg.norm(joints.reshape(n, 3, 2, 7)[..., :6], axis=-1)
            .mean(1)
            .argmax(1)
        )
        wrist = np.stack(
            [
                [
                    cv2.resize(
                        frame[side + 1], (128, 128), interpolation=cv2.INTER_AREA
                    )
                    for frame in clip
                ]
                for side, clip in zip(a, rgb)
            ]
        )
        xyz, rot = fk(joints[:, -1])
        ind = np.arange(n), a
        offset = (rot[ind] @ self.local_mm(wrist)[..., None])[..., 0] / 1000
        return correct(bank, xyz[ind] + offset), offset
