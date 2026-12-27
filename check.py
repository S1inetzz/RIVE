"""Check native weights and run a CPU policy forward without Qwen downloads."""
from pathlib import Path
import hashlib
import os

import torch
import numpy as np

root = Path(__file__).resolve().parent
weights = Path(os.environ.get("RIVE_WEIGHTS", root / "weights"))
for line in (root / "WEIGHTS.sha256").read_text().splitlines():
    expected, name = line.split()
    path = weights / Path(name).relative_to("weights")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Checksum mismatch for {path.name}")

from rive.policy import Policy

with np.load(weights / "geometry.npz", allow_pickle=False) as g:
    assert set(g.files) == {"K", "ext"} and g["ext"].shape == (1, 3, 4, 4)
torch.set_num_threads(2)
with torch.inference_mode():
    for i in range(4):
        model = Policy().eval()
        path = weights / "policy" / f"policy{i}.pt"
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        goal = model.goal(torch.zeros(1, 2, 132), torch.zeros(1, 12, 3584))
        actions, memory = model(torch.zeros(1, 1, 264 + 10752),
                                torch.zeros(1, 1, 38),
                                torch.zeros(1, 1, 588, 3072), goal)
        assert actions.shape == (1, 1, 8, 14) and torch.isfinite(actions).all()
print("Checksums, calibration and four policy forwards OK")
