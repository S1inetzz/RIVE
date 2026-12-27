from .paths import WEIGHTS as D
import torch, numpy as np


def calibration():
    g = np.load(D / "geometry.npz")
    E = torch.Tensor(g["ext"][0])
    K = torch.Tensor(g["K"])
    return (
        E[:, :3, :3],
        E[:, :3, 3],
        torch.Tensor([640, 480])
        / K.diagonal(dim1=1, dim2=2)[:, :2]
        * torch.Tensor([1, -1]),
    )


def project(xyz):
    r, t, s = calibration()
    p = (xyz[:, None] - t[None, :, None]) @ r
    dep = -p[..., 2]
    uv = p[..., :2] / dep[..., None].clamp_min(0.001) / s[:, None] + 0.5
    return uv, dep, ((dep > 0.01) & (uv.amin(-1) > 0.01) & (uv.amax(-1) < 0.99))
