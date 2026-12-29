import torch


def align(x):
    # [N,4,16,38] each row retains its own embedding basis and persistent track id.
    n = x.shape[0]
    p = x[..., :3]
    conf = x[..., 3].clamp(0, 1)
    score = x[..., 36:38]
    seed = p.flatten(1, 2)
    dist = torch.cdist(seed, seed, compute_mode="donot_use_mm_for_euclid_dist").reshape(
        n, 64, 4, 16
    )
    # One vote per member and physical hypothesis, no multiple votes from duplicate peaks.
    sim = torch.exp(-0.5 * (dist / 0.017) ** 2)
    vote = (sim[..., None] * (score * conf[..., None].sqrt())[:, None]).amax(-2)
    support = (sim * conf[:, None]).amax(-1).sum(-1)
    winner = (vote.sum(2) + 0.045 * support[..., None]).argmax(1)
    near = dist.gather(1, winner[..., None, None].expand(-1, -1, 4, 16))
    idx = (near + 0.005 * (1 - conf[:, None])).argmin(-1)
    return idx, near.gather(-1, idx[..., None]).squeeze(-1) < 0.031


def resolve(x, ix, accept):
    obj = (
        x[:, None]
        .expand(-1, 2, -1, -1, -1)
        .gather(3, ix[..., None, None].expand(-1, -1, -1, 1, x.shape[-1]))
        .squeeze(3)
    )
    wt = (0.05 + obj[..., 3]) * accept
    avg = (wt[..., None] * obj[..., :4]).sum(2) / wt.sum(2, keepdim=True).clamp_min(
        0.001
    )
    return torch.cat([avg, (obj[..., 4:36] * accept[..., None]).flatten(2)], -1)


def fuse(items, extra=False):
    x = torch.stack(items, 1)
    ix, ok = align(x)
    out = resolve(x, ix, ok)
    if not extra:
        return out
    # A terminal observation belongs to the following instruction in the cache.
    # Read its visual tracks by prior IDs, without using that instruction's scores.
    nxt = torch.cat([x[1:], x[-1:]])
    return out, resolve(nxt, ix, ok)[:, :, :4], ix, ok
