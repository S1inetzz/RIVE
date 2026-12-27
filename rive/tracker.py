from .vision import Net, G
import torch
import torch.nn.functional as F
from .paths import WEIGHTS

V = WEIGHTS / "vision"


def tracker(c):
    net = Net().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(
        torch.load(V / f"model{c}.pt", map_location="cuda", weights_only=True)
    )
    net.eval().requires_grad_(False)
    return net, torch.load(V / f"cal{c}.pt", map_location="cuda", weights_only=True)


def gather(q, ix):
    return q.gather(1, ix[..., None].expand(-1, -1, q.shape[-1]))


def peaks(a, n):
    x = a.reshape(-1, 1, G, G)
    return (
        a.masked_fill((x != F.max_pool2d(x, 3, 1, 1)).flatten(1), -100)
        .topk(n, 1)
        .indices
    )


def features(a, ix):
    x = a.reshape(-1, 1, G, G)
    local = F.avg_pool2d(x, 3, 1, 1).flatten(1)
    score = a.gather(1, ix)
    return torch.stack([score, score - local.gather(1, ix), torch.ones_like(score)], -1)


def enc(net, im):
    with torch.autocast("cuda", torch.bfloat16):
        return [r[:, 0].float() for r in net.encode(im[:, None])[:3]]


def detect(net, w, im, shift, *, encode=enc):
    a, k, x = encode(net, im)
    # Only retry uncertain frames. Request extra shifted views when a weak local peak occurs.
    ix = peaks(a, 12)
    c = (features(a, ix) @ w).sigmoid()
    retry = ((c < 0.85) & (c > 0.012)).any(1)
    if torch.is_tensor(shift):
        retry |= shift
    elif shift:
        retry = torch.ones_like(retry)
    if retry.any():
        inds = retry.nonzero().flatten()
        v = im[inds]
        scores = [a[inds]]
        xx = [x[inds]]
        keys = [k[inds]]
        for dx, dy in [(2, 0), (0, 2), (-2, -2), (1, -1)]:
            vv = v.clone()
            vv[:, 0] = vv[:, 0].roll((dy, dx), (1, 2))
            aa, kk, pp = encode(net, vv)
            depth = -((pp - net.cam) * net.rot[:, 2]).sum(-1, keepdim=True)
            pp -= depth * ((pp.new_tensor([dx, dy]) / 448 * net.sc) @ net.rot[:, :2].T)
            scores.append(aa)
            keys.append(kk)
            xx.append(pp)
        ss = torch.stack(scores, 1)
        sel = ss.argmax(1)
        aa = ss.amax(1)

        def best(arr):
            r = torch.stack(arr, 1)
            return r.gather(1, sel[:, None, :, None].expand(-1, 1, -1, r.shape[-1]))[
                :, 0
            ]

        # retain original peaks if reliable
        change = (aa > a[inds] + 0.35) & (a[inds] < 1.0)
        a[inds] = torch.where(change, aa, a[inds])
        x[inds] = torch.where(change[..., None], best(xx), x[inds])
        k[inds] = torch.where(change[..., None], best(keys), k[inds])
    ix = peaks(a, 16)
    return a, k, x, ix, (features(a, ix) @ w).sigmoid(), retry


@torch.inference_mode()
def tick(model, im, l, z, mem, fresh):
    net, w = model
    return update(net, detect(net, w, im, fresh), l, z, mem, fresh)


def update(net, detection, l, z, mem, fresh):
    """Assign detections to slots using the current language and memory."""
    a, k, x, ix, c, _ = detection
    B = len(a)
    role = None
    if mem is not None:
        anchor, state, prev, conf, age, role = mem
    if not torch.is_tensor(fresh) and fresh:
        role = None
    kp = gather(k, ix)
    xp = gather(x, ix)
    if mem is None:
        anchor = kp[:, :16].clone()
        state = anchor.clone()
        prev = xp[:, :16].clone()
        conf = c[:, :16].clone()
        age = torch.zeros_like(conf)
    rep = F.normalize(0.7 * anchor + 0.3 * state, dim=-1)
    same = rep @ kp.transpose(1, 2)
    distance = torch.cdist(prev, xp)
    assoc = (
        10 * same
        + 2 * torch.exp(-distance / 0.045)
        + 0.7 * c[:, None, :].clamp_min(0.0001).log()
    )
    # Greedy one-to-one matching, with rejection of weak associations
    assigned = torch.zeros(B, 16, dtype=torch.long, device="cuda")
    valid = torch.zeros_like(assigned, dtype=torch.bool)
    used = torch.zeros_like(c, dtype=torch.bool)
    avail = assoc.masked_fill((same < 0.54) | (c[:, None, :] < 0.12), -1000)
    for _ in range(16):
        val, ii = avail.flatten(1).max(1)
        slot = ii // 16
        det = ii % 16
        ok = val > 3
        one = F.one_hot(slot, 16).bool() & ok[:, None]
        assigned = torch.where(one, det[:, None], assigned)
        valid |= one
        used |= F.one_hot(det, 16).bool() & ok[:, None]
        avail = avail.masked_fill(valid[:, :, None] | used[:, None, :], -1000)
    # New high-confidence detections can fill lost or inactive slots
    born = torch.zeros_like(valid)
    for _ in range(16):
        unmatched = (c > 0.55) & ~used & ((same < 0.65) | ~valid[:, :, None]).all(1)
        open_slot = (~valid) & ((conf < 0.20) | (age > 4))
        ok = unmatched.any(1) & open_slot.any(1)
        det = c.masked_fill(~unmatched, -1).argmax(1)
        slot = conf.masked_fill(~open_slot, 2).argmin(1)
        one = F.one_hot(slot, 16).bool() & ok[:, None]
        assigned = torch.where(one, det[:, None], assigned)
        valid |= one
        born |= one
        used |= F.one_hot(det, 16).bool() & ok[:, None]
    obs = gather(kp, assigned)
    pos = gather(xp, assigned)
    anchor = torch.where(born[..., None], obs, anchor)
    state = torch.where(born[..., None], obs, state)
    qual = c.gather(1, assigned)
    age = torch.where(valid, 0, age + 1)
    conf = torch.where(valid, torch.maximum(conf * 0.93, qual), conf * 0.90)
    rep = F.normalize(0.7 * anchor + 0.3 * state, dim=-1)
    sim = rep @ k.transpose(1, 2)
    logit = sim * 19 + 1.25 * a[:, None]
    raw = logit.softmax(-1) @ x
    # Prefer measured peak when global attention spans multiple detections.
    obsxyz = torch.where(((raw - pos).norm(dim=-1) < 0.010)[..., None], raw, pos)
    lostxyz = torch.where(((raw - prev).norm(dim=-1) < 0.06)[..., None], raw, prev)
    prev = torch.where(valid[..., None], obsxyz, lostxyz)
    state = F.normalize(
        state + (0.25 * valid * qual)[..., None] * (obs - state), dim=-1
    )
    lang = net.ground(
        F.normalize(0.8 * anchor + 0.2 * state, dim=-1),
        l[:, None].expand(-1, 3, -1, -1),
        z[:, None].expand(-1, 3, -1, -1),
    )[:, 0]
    score = lang + conf.clamp_min(0.002).log()[:, None]
    if role is not None:
        score += (
            F.one_hot(role, 16).float()
            * 2.5
            * (1.0 if not torch.is_tensor(fresh) else (~fresh)[:, None, None].float())
            * (~born).float()[:, None]
        )
    role = score.argmax(-1)

    obs = torch.cat(
        [
            prev,
            conf[..., None],
            F.normalize(0.8 * anchor + 0.2 * state, dim=-1),
            score.softmax(-1).transpose(1, 2),
        ],
        -1,
    )
    return obs, (anchor, state, prev, conf, age, role)
