import torch
from paths import WEIGHTS, POLICY
from policy import Policy
from vision import Net
from grounding import Ground
from wrist import Fine
from planner import proprio
import numpy as np


def load(path):
    return torch.load(WEIGHTS / path, weights_only=True, map_location="cpu")


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(21)
    q = torch.from_numpy(proprio(np.zeros((2, 14)))).reshape(2, 1, 38)
    x = torch.randn(2, 1, 264 + 10752) * 0.01
    z = torch.randn(2, 1, 588, 3072)
    lang = torch.randn(1, 12, 3584) * 0.01
    for i in range(4):
        p = Policy().eval()
        p.load_executor(load(POLICY / f"policy{i}.pt"))
        Net().load_state_dict(load(f"vision/model{i}.pt"))
        Ground().load_state_dict(load(f"grounding/head{i}.pt"))
        w = load(f"wrist/fine{i}.pt")
        Fine(torch.zeros_like(w["base"])).load_state_dict(w)
        goal = p.goal(x[0, :, :264].reshape(1, 2, 132), lang)
        y, h, *rest = p(x, q, z, goal)
        assert y.shape == (2, 1, 8, 14) and h.shape == (2, 1, 16, 256)
        m = None
        for t in range(2):
            a, state, *_ = p(x[t : t + 1], q[t : t + 1], z[t : t + 1], goal, m)
            m = state[0]
            torch.testing.assert_close(a[0], y[t], atol=2e-5, rtol=2e-4)
        for a in [
            *rest,
            y,
            m,
            p.p.done(torch.cat((m[:, 0], q[-1]), -1)),
            p.verify(x[0, :, :3], x[1, :, :3], x[0, :, 132:135]),
        ]:
            assert a.isfinite().all()
        print("PASS", i, "parameters", sum(v.numel() for v in p.parameters()))


if __name__ == "__main__":
    check()
