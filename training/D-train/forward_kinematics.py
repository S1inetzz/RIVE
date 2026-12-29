import torch


def fk(q):
    q = q.reshape(-1, 2, 7)
    zero = q[..., 0] * 0
    one = zero + 1
    r = [
        torch.stack(v, -1)
        for v in [(zero, one, zero), (-one, zero, zero), (zero, zero, one)]
    ]
    p = torch.stack(
        [
            torch.stack([zero[:, 0] - 0.3, zero[:, 0] + 0.3], 1),
            zero - 0.45,
            zero + 0.765,
        ],
        -1,
    )
    for i, v in enumerate(
        [
            (0, 0, 0.0605),
            (0.02, 0, 0.04),
            (-0.264, 0, 0),
            (0.245, 0, -0.056),
            (0.06775, 0.0005, -0.0865),
            (0.02895, 0, 0.0865),
        ]
    ):
        for j, val in enumerate(v):
            if val:
                p = p + val * r[j]
        if i in (2, 5):
            r[1] = -r[1]
            r[2] = -r[2]
        a, b = [(0, 1), (2, 0), (2, 0), (2, 0), (0, 1), (1, 2)][i]
        c = torch.cos(q[..., i, None])
        s = torch.sin(q[..., i, None])
        r[a], r[b] = c * r[a] + s * r[b], c * r[b] - s * r[a]
    return p + 0.145 * r[0]
