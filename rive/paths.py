from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("RIVE_WEIGHTS", ROOT / "weights"))
POLICY = WEIGHTS / "policy"
MODELS = Path(os.environ.get("RIVE_MODELS", ROOT / "models"))
