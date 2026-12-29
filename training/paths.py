"""Resolve external data and model paths without loading any assets."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def location(name, default):
    return Path(os.getenv("RIVE_" + name, default)).expanduser().resolve()


DATA = location("DATA", ROOT / "data")
WEIGHTS = location("WEIGHTS", ROOT / "weights")
RUN = location("RUNS", ROOT / "runs") / os.getenv("RIVE_RUN", "default")
POLICY = location("POLICY", WEIGHTS / "policy")
MODELS = location("MODELS", ROOT / "models")
SHARDS = location("SHARDS", MODELS / "shards")
TMP = location("SIM", ROOT / "simulator")
