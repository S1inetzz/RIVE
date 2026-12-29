import numpy as np


def fk(q, jac=False):
    q = np.asarray(q, dtype=float).reshape(-1, 2, 7)
    n = len(q)
    r = np.broadcast_to([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], (n, 2, 3, 3)).copy()
    p = np.broadcast_to([[-0.3, -0.45, 0.765], [0.3, -0.45, 0.765]], (n, 2, 3)).copy()
    axes = []
    orig = []
    for i, v in enumerate(
        [
            [0, 0, 0.0605],
            [0.02, 0, 0.04],
            [-0.264, 0, 0],
            [0.245, 0, -0.056],
            [0.06775, 0.0005, -0.0865],
            [0.02895, 0, 0.0865],
        ]
    ):
        p += r @ v
        if i in (2, 5):
            r[..., 1:] *= -1
        a, b = [(0, 1), (2, 0), (2, 0), (2, 0), (0, 1), (1, 2)][i]
        if jac:
            axes.append(r[..., 3 - a - b].copy())
            orig.append(p.copy())
        c = np.cos(q[:, :, i, None])
        t = np.sin(q[:, :, i, None])
        x = r[..., a].copy()
        y = r[..., b].copy()
        r[..., a] = c * x + t * y
        r[..., b] = c * y - t * x
    p += 0.145 * r[..., 0]
    if not jac:
        return p, r
    w = np.stack(axes, -2)
    return (
        p,
        r,
        np.concatenate(
            [np.cross(w, p[..., None, :] - np.stack(orig, -2)), w * 0.18], -1
        ).swapaxes(-1, -2),
    )
