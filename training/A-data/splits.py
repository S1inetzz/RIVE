"""Compare evaluation scenes against the layouts used for data collection."""
from pathlib import Path
import json
import os

from generate_classification import PART, TASK, signature


def classification_split(data):
    source = os.getenv("RIVE_TRAIN_LAYOUTS")
    if not source:
        return {}
    folder = Path(source)
    groups = json.loads((folder / "groups.json").read_text())
    if not groups or not all(groups):
        raise ValueError("Empty training layout manifest")

    def at(root, card, index):
        return root / str(card) / PART / "0" / f"{TASK}_{index}.json"

    train = {}
    for c, group in enumerate(groups):
        for i, (seed, layout, count) in enumerate(group):
            key = signature(json.loads(at(folder, c, i).read_text()))
            if len(key) != count or (seed, layout) in train:
                raise ValueError("Inconsistent training layout manifest")
            train[seed, layout] = key
    records = sorted((data / "classification/records").glob("*.npz"))
    if not records:
        return {}
    import numpy as np
    seen = set()
    for path in records:
        with np.load(path, allow_pickle=False) as record:
            key = tuple(map(int, record["layout"].flatten()[:2]))
            if key not in train:
                raise ValueError(f"Unmatched training record: {path.name}")
            seen.add(train[key])
    result = {}
    for c in range(4):
        for i in range(8):
            file = at(data / "layouts/jc", c, i)
            key = signature(json.loads(file.read_text()))
            result[c, i] = "seen" if key in seen else "unseen"
    return result
