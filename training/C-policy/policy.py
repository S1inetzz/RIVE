from planner import Planner, mlp, nn, torch


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "origin", torch.tensor([0.0, -0.15, 0.85]), persistent=False
        )
        self.p = Planner()
        self.p.pos = nn.Parameter(torch.zeros(1, 1, 588, 1536))
        self.obj = mlp(132, 256)
        self.key = mlp(256 * 3, 256)
        self.where = mlp(256 + 8, 4)
        self.phys = mlp(256 + 6 + 2 + 38, 39)
        self.context = mlp(256 + 9, 256)
        self.tags = nn.Parameter(torch.randn(1, 1, 2, 256) * 0.08)
        self.needs = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.outcome = nn.Sequential(
            nn.Linear(9, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def load_executor(self, state):
        """Accept full policies or exports without the two training-only heads."""
        own = self.state_dict()
        auxiliary = {k for k in own if k.startswith(("p.phys.", "p.future."))}
        if set(own) - set(state) == auxiliary:
            state = {**state, **{name: own[name] for name in auxiliary}}
        self.load_state_dict(state, strict=True)

    def verify(self, start, now, ref):
        delta = now - ref
        shift = now - start
        return self.outcome(
            torch.cat([delta, delta.abs(), shift], -1).float() * 10
        ).squeeze(-1)

    def goal(self, x, l):
        cmd = self.p.lang(l.float().reshape(len(l), 3, 4, 3584).mean(2).flatten(1) * 55)
        obj = self.obj(self.norm(x)).flatten(1)
        key = self.key(torch.cat([obj, cmd], -1))
        return key, cmd

    def norm(self, x):
        return torch.cat(
            [(x[..., :3] - self.origin) * 5, x[..., 3:4], x[..., 4:] * 5], -1
        )

    def forward(self, x, q, raw, cond, m=None):
        key, cmd = cond
        p = self.p
        T, B = x.shape[:2]
        obs = self.norm(x[..., :264].reshape(T, B, 2, 132))
        obj = self.obj(obs) + self.tags
        xyz, ref = obs[..., :3].unbind(2)
        conf = obs[..., 3]
        cue = key[None].expand(T, -1, -1)
        where = self.where(torch.cat([cue, xyz, ref, conf], -1)).float()
        place = where[..., :3]
        rel = torch.cat([xyz, xyz.repeat(1, 1, 2) - q[..., 14:20]], -1)
        tail = self.phys(torch.cat([cue, ref, place, conf, q], -1))
        geom = torch.cat([xyz, q[..., 14:20], rel[..., 3:] * 1.2, tail], -1)
        a = p.sense(q)
        b = p.rel(rel)
        g = p.geometry(geom)
        selected = self.context(torch.cat([cue, xyz, ref, place], -1))
        lang = 0.3 * p.lang(x[..., 264:].float() * 55) + 0.45 * cue + 0.22 * cmd[None]
        ctx = p.kv(torch.cat([obj, torch.stack([a, b, g, lang, cue, selected], 2)], 2))
        v = p.raw(raw)
        v = v + p.pos.to(v.dtype)
        ctx = torch.cat([ctx, v], 2).unflatten(-1, (3, 512))
        u = a + b + 0.5 * g + 0.55 * lang
        seeds = p.seed(u).unflatten(-1, (16, 256))
        if m is None:
            m = p.initial.expand(B, -1, -1)
        states = []
        routes = []
        experts = []
        for t in range(T):
            h = 0.9 * m + p.anchor + 0.22 * seeds[t]
            for i, block in enumerate(p.blocks):
                h, pr, y = block(h, ctx[t, :, :, i])
                routes.append(pr)
            m = p.write(h)
            states.append(m)
            experts.append(y)
        h = torch.stack(states)
        e = torch.stack(experts)
        z = p.read(torch.cat([h[:, :, 0], h.mean(2), u], -1))
        aux = p.phys(torch.cat([z, e[:, :, 0]], -1))
        future = p.future(torch.cat([z, e[:, :, 1]], -1))
        with torch.autocast("cuda", enabled=False):
            act = p.action(torch.cat([z.float(), q, rel], -1)).reshape(T, B, 8, 14)
        return (
            act,
            h,
            aux.float(),
            future.float(),
            torch.stack(routes).mean((0, 1, 2)),
            where,
        )
