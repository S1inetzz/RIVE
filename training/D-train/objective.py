"""Joint policy objective. Sequence tensors are time-major."""
import torch
import torch.nn.functional as F

from forward_kinematics import fk


def objective(net, outputs, cond, q, Y, tips, Delta, Held, Fut, E, N, OK,
              Roles, Mask, stats, gate_target, ev):
    p, h, aux, fut, route, world = outputs
    mu, std, lo, hi = stats
    T, B = q.shape[:2]
    ids = torch.arange(B, device=q.device)
    ts = torch.arange(T, device=q.device)[:, None]
    pw = q.new_ones(1) * 5
    valid = (ts < N).float()
    w = valid * OK
    u = valid * Mask[:, 0]

    def mean(x, w):
        return (x * w).sum() / w.sum().clamp_min(1)

    def err(x, y, d):
        return F.smooth_l1_loss(x, y, beta=0.02, reduction="none").mean(d)

    act = mean(err(p, Y, (-1, -2)), w)
    geo = mean(
        err(
            fk((p * std + mu).clamp(lo, hi)).reshape(T, B, 8, 2, 3),
            tips,
            (-1, -2, -3),
        ),
        w,
    )
    rel = mean(err(aux[..., :6], Delta, -1), u)
    grip = mean(
        F.binary_cross_entropy_with_logits(
            aux[..., 6:], Held, pos_weight=pw, reduction="none"
        ).mean(-1),
        u,
    )
    future = mean(err(fut, Fut, -1), w)
    past = torch.cat([net.p.initial[None, None].expand(1, B, -1, -1), h], 0)[:, :, 0]
    yes = net.p.done(torch.cat([past[N, ids], E], -1)).squeeze(-1)
    no = net.p.done(torch.cat([past[:-1], q], -1)).squeeze(-1)
    check = F.binary_cross_entropy_with_logits(yes, OK) + mean(F.softplus(no), valid)
    align = mean(
        err(world[..., :3], (Roles[:, 2][None].expand(T, -1, -1) - net.origin) * 5, -1),
        u * OK,
    )
    dist = mean(
        F.binary_cross_entropy_with_logits(
            world[..., 3], Mask[:, 1][None].expand(T, -1), reduction="none"
        ),
        valid,
    )
    # The verifier only gets predicted scene coordinates at test time.
    ctx = cond[1].float().detach()
    need = net.needs(ctx).squeeze(-1)
    gate = F.binary_cross_entropy_with_logits(need, gate_target)
    start, end, ref, other = ev[:, :12].split(3, -1)
    real = net.verify(start, end, ref)
    actual = mean(
        F.binary_cross_entropy_with_logits(real, ev[:, 13], reduction="none"),
        ev[:, 12] * (1 + 7 * ev[:, 13]),
    )
    # Miss: no displacement. Drop: outside destination along the transport path.
    # Misdirection: same placement, but the instruction requires a different basket.
    drift = torch.randn_like(start) * 0.005
    miss = net.verify(start, start + drift, ref)
    fall = net.verify(
        start,
        start.lerp(ref, torch.rand((len(start), 1), device=q.device) * 0.55) + drift,
        ref,
    )
    wrong = net.verify(start, end, other)
    negative = mean(
        (F.softplus(miss) + F.softplus(fall) + F.softplus(wrong)) / 3,
        ev[:, 12] * ev[:, 13],
    )
    verify = gate + actual + 0.45 * negative
    loss = (
        0.10 * verify
        + act
        + 1.8 * geo
        + 0.06 * rel
        + 0.012 * grip
        + 0.05 * future
        + 0.055 * check
        + 0.01 * ((route - 0.25) ** 2).sum()
        + 0.07 * align
        + 0.008 * dist
    )
    return loss, dict(action=act, geometry=geo, relative=rel, grip=grip,
                      future=future, completion=check, alignment=align,
                      reference=dist, verification=verify, routing=((route - 0.25) ** 2).sum())
