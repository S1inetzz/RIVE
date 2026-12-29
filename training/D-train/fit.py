import torch, numpy as np, sys, time
from torch import nn
from objective import objective
from policy import Policy
from planner import proprio
from consensus import fuse
from paths import RUN, DATA, WEIGHTS
from projection import project
from forward_kinematics import fk

R = DATA / "classification"
M = DATA / "stack_a"
c, roundno, steps = map(int, sys.argv[1:4])
P = RUN
(P / str(roundno)).mkdir(exist_ok=True, parents=True)
prev = WEIGHTS / "init" if roundno == 1 else P / "1"
torch.manual_seed(971 + c)
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = True
net = Policy()
torch.set_rng_state(torch.load(WEIGHTS / "init" / f"rng{c}.pt", weights_only=True))
sd = torch.load(prev / f"policy{c}.pt", map_location="cpu", weights_only=True)
if roundno == 1:
    gen = torch.Generator().manual_seed(17031 + c)
    for k, w in list(sd.items()):
        if not k.startswith("p.blocks."):
            continue
        if ".route." in k:
            sd[k] = torch.cat([w, w])
        if ".up." in k:
            sd[k] = torch.cat([w, w[384:]])
        if ".down." in k:
            # Equal and opposite perturbations cancel at initialization but break gradient symmetry.
            a = w[:, 384:]
            eps = torch.randn(a.shape, generator=gen) * a.std() * 0.05
            sd[k] = torch.cat([w[:, :384], a + eps, a - eps], 1)
net.load_state_dict(sd, strict=True)
del sd
net.cuda()
mu, std, lo, hi, *_ = torch.load(
    WEIGHTS / "stats.pt", map_location="cuda", weights_only=True
)
groups = [[], [], []]
for k, p in net.named_parameters():
    groups[
        2
        if k.startswith(("needs.", "outcome."))
        else 0
        if k.startswith("p.")
        else 1
        if k.startswith(
            ("g.", "roles", "place", "ref", "merge", "coord", "maps", "has_ref")
        )
        else 2
    ].append(p)
opt = torch.optim.AdamW(
    [dict(params=g, lr=l) for g, l in zip(groups, [1.8e-5, 3e-5, 1.0e-4])],
    weight_decay=0.005,
    fused=True,
)
T = 12
B = 12
data = []
xs = []
zs = []
off = 0

M2 = DATA / "stack_b"
rng = np.random.default_rng(971 + c)
pools = [sorted(m.glob("?/f*.pt")) for m in [M, M2]]
for pool in pools:
    assert len(pool) == 120
    rng.shuffle(pool)
files = [f for a in zip(*pools) for f in a]
limit = 80
Z = torch.empty((190 * limit, 588, 3072), device="cuda", dtype=torch.float16)
cpu = []
pairs = set()
for f in files:
    z, x, g, h, l = torch.load(f, map_location="cpu", mmap=True, weights_only=True)
    r = np.load(f.with_name("b" + f.stem[1:] + ".npz"))
    q = r["states"]
    pos = r["pos"]
    a = r["a"]
    good = r["good"]
    order = r["order"]
    assert z.shape == (38, 5, 588, 3072) and x.shape == (38, 5, 10812)
    vis = fuse(
        [
            torch.load(
                DATA
                / "tracking"
                / f"cam{c0}_{f.parent.parent.name}_{f.parent.name}_{f.stem}.pt",
                map_location="cpu",
                weights_only=True,
            ).flatten(0, 1)
            for c0 in range(4)
        ]
    )
    xs.append(torch.cat([vis.flatten(1), x.flatten(0, 1)[:, 60:].float()], 1).cuda())
    if off < len(Z):
        Z[off : off + 190].copy_(z.flatten(0, 1))
    else:
        cpu.append(z.flatten(0, 1))
    for layout in r["layout"]:
        pairs.add((int(layout) + 100 * int(f.parent.parent == M2), tuple(order)))
    Q = torch.from_numpy(proprio(q.reshape(-1, 14)).reshape(39, 5, 38))
    tip = fk(torch.tensor(q)).reshape(39, 5, 2, 3)
    for s, (start, end) in enumerate([(0, 10), (10, 22), (22, 34), (34, 38)]):
        n = end - start
        t = torch.arange(T).clamp_max(n - 1) + start
        j = off + t[None] * 5 + torch.arange(5)[:, None]
        obj = order[min(2, s)]
        target = torch.tensor(pos[::4, :, obj], dtype=torch.float32)
        ref = order[max(s - 1, 0)]
        roles = torch.stack(
            [
                target[start],
                torch.tensor(pos[4 * start, :, ref], dtype=torch.float32),
                target[end],
            ],
            1,
        )
        uv = project(roles)[0][:, 0] * 56
        mask = torch.tensor([[s < 3, 0 < s < 3, s < 3]] * 5).float()
        ok = torch.tensor(good[:, s]).float()
        delta = target[t, :, None] - tip[t]
        held = (
            (delta.norm(dim=-1) < 0.035)
            & (torch.tensor(q)[t, :, 6::7] < 0.55)
            & (target[t, :, 2:] > 0.7915)
        )
        future = (
            tip[(t[:, None] + torch.tensor([1, 2, 4, 8])).clamp_max(end)] - tip[t, None]
        )
        data.append(
            (
                j,
                l[s],
                Q[t].transpose(0, 1),
                Q[end],
                torch.tensor(a).float().reshape(5, 38, 8, 14)[:, t],
                ok,
                torch.full((5,), n),
                mask,
                roles,
                uv,
                delta.transpose(0, 1).flatten(2) * 5,
                held.transpose(0, 1).float(),
                future.permute(2, 0, 1, 3, 4).flatten(2) * 5,
                target[t].transpose(0, 1),
            )
        )
    off += 190
assert len(pairs) == 1200
I0 = len(data) * 5
cls = []
ver = []
failure = []
audit = []
allfiles = [(x, None) for x in sorted((R / "features").glob("*.pt"))]
assert len(allfiles) == 600
for rd in range(1, roundno + 1):
    root = DATA / "recovery" / str(rd)
    allfiles.extend(
        [
            (root / "features" / x.name, root)
            for x in sorted((root / "cache").glob("*.pt"))
        ]
    )
positive = []
negatives = []
for f, root in allfiles:
    z, x, l, ann = torch.load(f, map_location="cpu", mmap=True, weights_only=True)
    r = np.load((R / "records" if root is None else root / "roll") / (f.stem + ".npz"))
    q = r["q"]
    pos = r["pos"]
    a = r["a"]
    assert len(z) == len(q) - 1 == len(a) // 8
    vis, terminal, l, _ = torch.load(
        (R if root is None else root) / "cache" / f.name,
        map_location="cpu",
        weights_only=True,
    )
    xs.append(torch.cat([vis.flatten(1), x.float()], 1).cuda())
    Q = torch.tensor(proprio(q))
    tip = fk(torch.tensor(q)).reshape(-1, 2, 3)
    A0 = torch.tensor(a).float().reshape(-1, 8, 14)
    cls.append(z)
    for ss, (start, end, k, b, relay, ok, txt, src, rank) in enumerate(ann):
        n = end - start
        assert 0 < n <= T
        t = torch.arange(T).clamp_max(n - 1) + start
        target = torch.tensor(pos[:, k]).float()
        roles = torch.stack(
            [target[start], torch.tensor(pos[start, b]).float(), target[end]]
        )[None]
        block = root is not None or ss < len(ann) - 1
        mask = torch.tensor([[block, block and not relay, block]]).float()
        delta = target[t, None] - tip[t]
        held = (
            (delta.norm(dim=-1) < 0.055)
            & (torch.tensor(q)[t, 6::7] < 0.6)
            & (target[t, 2:] > 0.81)
        )
        future = (
            tip[(t[:, None] + torch.tensor([1, 2, 4, 8])).clamp_max(end)] - tip[t, None]
        )
        success = float(ok or (relay and ss + 1 < len(ann) - 1 and ann[ss + 1][2] == k))
        used = block and not relay
        if used and not ok:
            failure.append(len(ver))
        if root is not None:
            (positive if success else negatives).append(len(data) - I0 // 5 + I0)
        # A second basket from the same demonstration is a counterfactual reference.
        basket_count = len(r["cats"])
        alt = pos[start, basket_count + (b - basket_count + 1 + ss % 2) % 3]
        init = vis[start, 0, :3]
        ref = vis[start, 1, :3]
        final = terminal[end - 1, 0, :3]
        ver.append(
            torch.cat(
                [
                    init,
                    final,
                    ref,
                    torch.tensor(alt).float(),
                    torch.tensor([float(used), success]),
                ]
            )
        )
        if used and ss == 0:
            audit.append(float((init - target[start]).norm() * 1000))
        data.append(
            (
                (t + off)[None],
                l[ss : ss + 1],
                Q[t][None],
                Q[end : end + 1],
                A0[t][None],
                torch.tensor([success]),
                torch.tensor([n]),
                mask,
                roles,
                torch.zeros(1, 3, 2),
                delta.flatten(1)[None] * 5,
                held.float()[None],
                future.flatten(1)[None] * 5,
                target[t][None],
            )
        )
    off += len(z)
    if len(cls) % 100 == 0:
        print("CLASS", len(cls), time.ctime())
assert len(cls) == len(allfiles) and len(failure) >= 51
print("RECOVERY", len(positive), len(negatives), flush=True)
assert positive
base_n = len(data) - I0 // 5 - len(positive) - len(negatives)
positive = torch.tensor(positive)

V = torch.stack(ver).cuda()
Fails = torch.tensor(failure, device="cuda")
print(
    "audit first direct mm",
    len(audit),
    np.mean(audit),
    np.median(audit),
    "failed",
    len(failure),
    time.ctime(),
)
X = torch.cat(xs)
del xs, zs
J = torch.cat([v[0] for v in data])
host = torch.empty((8 * T, 588, 3072), dtype=torch.float16, pin_memory=True)
staging = torch.empty_like(host, device="cuda")
sample = torch.empty(8, dtype=torch.long, device="cuda")
copydone = torch.cuda.Event()
cl_off = np.cumsum([240 * 190] + [len(z) for z in cls])
cl_ix = np.searchsorted(cl_off, J[I0:, 0].numpy(), side="right") - 1
assert cl_ix.min() == 0 and cl_ix.max() == len(cls) - 1


def feed():
    copydone.synchronize()
    sel = torch.cat(
        [
            torch.randint(limit // 2, 120, (4,)) * 40
            + torch.arange(4) % 2 * 20
            + torch.randint(20, (4,)),
            torch.randint(I0, I0 + base_n, (3,)),
            positive[torch.randint(len(positive), (1,))],
        ]
    )
    if negatives and torch.rand(()) < 0.18:
        sel[-1] = negatives[int(torch.randint(len(negatives), (1,)))]
    for j, idx in enumerate(J[sel].unbind()):
        if j < 4:
            block = int(idx[0]) // 190
            torch.index_select(
                cpu[block - limit], 0, idx - block * 190, out=host[j * T : (j + 1) * T]
            )
        else:
            block = cl_ix[int(sel[j]) - I0]
            torch.index_select(
                cls[block], 0, idx - int(cl_off[block]), out=host[j * T : (j + 1) * T]
            )
    sample.copy_(sel)
    staging.copy_(host, non_blocking=True)
    copydone.record()


feed()
I, L, Q, E, A, OK, N, Mask, Roles, UV, Delta, Held, Fut, Target = [
    torch.cat(v).cuda() for v in zip(*data)
]
assert all(v.isfinite().all() for v in [X, Q, E, A, Roles, UV, Target])
Y = (A - mu) / std
tips = fk(A).reshape(len(A), T, 8, 2, 3)
print("memory", torch.cuda.memory_allocated() / 2**30, "lang", L.shape)
print(
    "data", len(I), OK[:I0].reshape(-1, 4, 5).sum((0, 2)), OK[I0:].sum(), time.ctime()
)


def step():
    opt.zero_grad(set_to_none=True)
    i = torch.cat(
        [
            torch.randint(limit // 2, (4,), device="cuda") * 40
            + (torch.arange(4, device="cuda") % 2) * 20
            + torch.randint(20, (4,), device="cuda"),
            sample,
        ]
    )

    def pick(r):
        return r[i].transpose(0, 1)

    j = pick(I)
    q = pick(Q) + torch.randn_like(pick(Q)) * 0.002
    with torch.autocast("cuda", torch.bfloat16):
        cond = net.goal(X[j[0], :264].reshape(B, 2, 132), L[i])
        p, h, aux, fut, route, world = net(
            X[j],
            q,
            torch.cat([Z[j[:, :4]], staging.view(8, T, 588, 3072).transpose(0, 1)], 1),
            cond,
        )
    vi = i[-4:] - I0
    gate = torch.cat([torch.zeros(8, device="cuda"), V[vi, 12]])
    ev = V[torch.cat([vi, Fails[torch.randint(len(failure), (4,), device="cuda")]])]
    loss, metrics = objective(
        net, (p, h, aux, fut, route, world), cond, q, pick(Y), pick(tips),
        pick(Delta), pick(Held), pick(Fut), E[i], N[i], OK[i], Roles[i], Mask[i],
        (mu, std, lo, hi), gate, ev,
    )
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    return torch.stack([metrics[k].detach() for k in (
        "action", "geometry", "completion", "alignment", "reference", "verification"
    )])


stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(5):
        feed()
        loss = step()
        opt.step()
torch.cuda.current_stream().wait_stream(stream)
print("warm", loss.tolist(), time.ctime())
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    loss = step()
for t in range(5, steps):
    if t in (int(steps * 0.7), int(steps * 0.91)):
        for pg in opt.param_groups:
            pg["lr"] *= 0.3
    feed()
    graph.replay()
    opt.step()
    if (t + 1) % 200 == 0 or t + 1 == steps:
        print(t + 1, loss.tolist(), time.ctime())
        assert torch.isfinite(loss).all()
    if steps > 10 and ((t + 1) % 800 == 0 or t + 1 == steps):
        dest = P / str(roundno) / f"policy{c}.pt"
        torch.save(net.state_dict(), dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
print("peak", torch.cuda.max_memory_allocated() / 2**30)
print("COMPLETE", time.ctime())
