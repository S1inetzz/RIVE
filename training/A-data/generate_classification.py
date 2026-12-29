"""Generate classification layouts for four RoboDojo workers."""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np

PART = Path("Eval_Layout/RoboDojo/arx_x5")
TASK = "classify_objects_by_language"
SEEDS = (31001, 31002)


def objects(scene):
    for items in scene["Rigid"].values():
        yield from items


def signature(scene):
    return tuple(sorted(tuple(np.round(b["default_pos"][:2], 3)) for b in objects(scene)))


@lru_cache(None)
def vertices(path):
    return np.asarray(json.loads(path.read_text())["geometry"]["aligned_bbox"]["vertices"])


def bounds(assets, obj):
    folder = assets / "Object/RoboDojo/Rigid" / obj["category"]
    points = vertices(folder / f"{obj['category_idx']:05d}/metadata.json") * obj["scale"]
    q = np.asarray(obj["default_ori"])
    w, x, y, z = q / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    xy = (points @ (np.eye(3) + 2 * (w * skew + skew @ skew)).T)[:, :2]
    return xy.min(0), xy.max(0)


def sample(assets, rng, base, pool):
    scene = deepcopy(rng.choice(base))
    scene["Rigid"] = {}
    for i, category in enumerate(rng.sample(sorted(pool), 3)):
        items = scene["Rigid"][category] = []
        for j in range(rng.randint(2, 3)):
            item = deepcopy(rng.choice(pool[category]))
            item["label"] = f"cat{i}_{j}"
            items.append(item)

    boxes = []
    for item in objects(scene):
        lo, hi = bounds(assets, item)
        for _ in range(200):
            pos = np.array([rng.uniform(*item["xlim"]), rng.uniform(*item["ylim"])])
            a, b = lo + pos, hi + pos
            if a[0] < -0.48 or b[0] > 0.48 or a[1] < -0.27 or b[1] > -0.045:
                continue
            if all(np.any(b + 0.01 < lower) or np.any(h + 0.01 < a) for lower, h in boxes):
                boxes.append((a, b))
                item["default_pos"][:2] = pos.tolist()
                break
        else:
            return None
    return scene


def generate(assets):
    def read(seed, index):
        path = assets / PART / str(seed) / f"{TASK}_{index}.json"
        return json.loads(path.read_text())

    reserved = {signature(read(s, i)) for s in range(3) for i in range(50)}
    for file in (assets / PART).glob(f"*/{TASK}_*.json"):
        reserved.add(signature(json.loads(file.read_text())))
    base = [read(s, i) for s in range(3) for i in range(50, 55)]
    pool = {}
    for scene in base:
        reserved.add(signature(scene))
        for item in objects(scene):
            pool.setdefault(item["category"], []).append(item)

    scenes = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        count = 0
        for _ in range(2000):
            scene = sample(assets, rng, base, pool)
            if scene is None or signature(scene) in reserved:
                continue
            reserved.add(signature(scene))
            scenes[seed, count] = scene
            count += 1
            if count == 50:
                break
        if count != 50:
            raise RuntimeError(f"Insufficient valid layouts for seed {seed}")
    return scenes


def write(assets, output):
    if output.exists():
        raise FileExistsError(output)
    scenes = generate(assets)
    groups = [[] for _ in range(4)]
    rows = [(s, i, len(signature(v))) for (s, i), v in scenes.items()]
    for row in sorted(rows, key=lambda x: -x[2]):
        group = min((g for g in groups if len(g) < 25), key=lambda g: sum(r[2] for r in g))
        group.append(row)
    output.mkdir(parents=True)
    for card, group in enumerate(groups):
        folder = output / str(card) / PART / "0"
        folder.mkdir(parents=True)
        for index, (s, i, _) in enumerate(group):
            (folder / f"{TASK}_{index}.json").write_text(json.dumps(scenes[s, i]))
    (output / "groups.json").write_text(json.dumps(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.assets, args.output)
