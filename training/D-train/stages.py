"""A portable, single-stage adapter for the joint objective."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from forward_kinematics import fk
from objective import objective
from planner import proprio
from policy import Policy


def read_stage(path):
    with np.load(path, allow_pickle=False) as data:
        n = len(data["actions"])
        if not 1 <= n <= 12:
            raise ValueError(f"{path}: expected 1 to 12 chunks")
        shapes = {
            "actions": (n, 8, 14), "joints": (n + 1, 14), "target": (n + 1, 3),
            "observations": (n, 11016), "tokens": (n, 588, 3072),
            "language": (12, 3584), "flags": (4,), "evidence": (4, 3),
        }
        stage = {}
        for name, shape in shapes.items():
            if name not in data:
                raise ValueError(f"{path}: missing {name}")
            value = data[name]
            if value.shape != shape or value.dtype.kind not in "fiu":
                raise ValueError(f"{path}: {name} expected {shape}, got {value.shape} {value.dtype}")
            tensor = torch.from_numpy(value.astype(np.float32, copy=False))
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{path}: nonfinite {name}")
            stage[name] = tensor
    flags = stage["flags"]
    if not ((flags == 0) | (flags == 1)).all():
        raise ValueError(f"{path}: flags must be binary")
    return stage


def compute(net, batch, stats):
    joints, target = batch["joints"], batch["target"]
    n = len(joints) - 1
    device = joints.device
    q = torch.from_numpy(proprio(joints.cpu().numpy())).to(device)
    x = batch["observations"][:, None]
    cond = net.goal(x[0, :, :264].reshape(1, 2, 132), batch["language"][None])
    outputs = net(x, q[:-1, None], batch["tokens"][:, None], cond)
    ok, active, reference, classify = batch["flags"].unbind()
    tips = fk(joints)
    delta = target[:-1, None] - tips[:-1]
    held = ((delta.norm(dim=-1) < 0.035 + 0.020 * classify)
            & (joints[:-1, 6::7] < 0.55 + 0.05 * classify)
            & (target[:-1, 2:] > 0.7915 + 0.0185 * classify))
    t = torch.arange(n, device=device)[:, None]
    future = tips[(t + torch.tensor([1, 2, 4, 8], device=device)).clamp_max(n)] - tips[:-1, None]
    evidence = batch["evidence"]
    roles = torch.stack((target[0], evidence[2], target[-1]))[None]
    mask = torch.stack((active, reference, active))[None]
    gate = (classify * reference * active).reshape(1)
    ev = torch.cat((evidence.flatten(), gate, ok.reshape(1)))[None]
    actions = batch["actions"]
    mu, std, _, _ = stats
    loss, metrics = objective(
        net, outputs, cond, q[:-1, None], ((actions - mu) / std)[:, None],
        fk(actions).reshape(n, 1, 8, 2, 3), delta.reshape(n, 1, 6) * 5,
        held.float()[:, None], future.reshape(n, 1, 24) * 5, q[-1:],
        torch.tensor([n], device=device), ok.reshape(1), roles, mask, stats, gate, ev,
    )
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite objective")
    return loss, metrics, outputs


def mock(n=2):
    rng = np.random.default_rng(19)
    def noise(*shape):
        return rng.normal(0, 0.01, shape).astype("f")
    return dict(actions=noise(n, 8, 14), joints=noise(n + 1, 14),
                target=noise(n + 1, 3) + [0, -0.15, 0.85],
                observations=noise(n, 11016), tokens=noise(n, 588, 3072),
                language=noise(12, 3584), flags=np.ones(4, dtype="f"),
                evidence=noise(4, 3))


@torch.inference_mode()
def smoke():
    torch.manual_seed(971)
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "stage.npz"
        np.savez(file, **mock())
        stage = read_stage(file)
    net = Policy().eval()
    unit = torch.ones(14)
    loss, metrics, out = compute(net, stage, (unit * 0, unit, -unit, unit))
    assert out[0].shape == (2, 1, 8, 14) and out[1].shape == (2, 1, 16, 256)
    assert all(torch.isfinite(v).all() for v in (*out, *metrics.values()))
    torch.testing.assert_close(out[4].sum(), torch.tensor(1.0))
    x = stage["observations"][:, None]
    q = torch.from_numpy(proprio(stage["joints"][:-1].numpy()))[:, None]
    cond = net.goal(x[0, :, :264].reshape(1, 2, 132), stage["language"][None])
    state = None
    for i in range(2):
        pred, h, *_ = net(x[i:i+1], q[i:i+1], stage["tokens"][i:i+1, None], cond, state)
        torch.testing.assert_close(pred[0], out[0][i], atol=2e-5, rtol=2e-4)
        state = h[0]
    print(f"PASS | actions {tuple(out[0].shape)} | {len(metrics)} terms | loss {loss.item():.6f}")


def execute(args):
    torch.set_num_threads(2)
    if args.command == "check":
        return smoke()
    files = sorted(args.data.glob("*.npz"))
    if not files:
        raise ValueError(f"No stage files in {args.data}")
    if args.command == "train":
        if args.steps < 1:
            raise ValueError("--steps must be positive")
        if args.output.exists():
            raise FileExistsError(args.output)
    actions = torch.cat([read_stage(f)["actions"].flatten(0, 1) for f in files])
    print(f"Validated {len(files)} stages, {len(actions)} action frames")
    if args.command == "validate":
        return
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    stats = tuple(x.to(device) for x in (
        actions.mean(0), actions.std(0, unbiased=False).clamp_min(1e-5),
        actions.amin(0), actions.amax(0)))
    net = Policy().to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.005)
    for step in range(args.steps):
        path = files[int(rng.integers(len(files)))]
        batch = {k: v.to(device) for k, v in read_stage(path).items()}
        opt.zero_grad(set_to_none=True)
        loss, _, _ = compute(net, batch, stats)
        loss.backward()
        clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step + 1 == args.steps:
            print(f"step {step+1} loss {loss.item():.6f}")
    args.output.mkdir(parents=True)
    torch.save(net.state_dict(), args.output / "policy.pt")
    torch.save(stats, args.output / "stats.pt")
