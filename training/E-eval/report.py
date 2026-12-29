import csv, json
from paths import RUN, DATA
from splits import classification_split
import numpy as np


def read(f):
    return json.loads(f.read_text())


def summarize(p):
    split_map = classification_split(DATA)
    rows = []
    routing = []
    for tag in ["jc", "jl", "jn"]:
        for c in range(4):
            root = p / f"{tag}U0FP{c}"
            for name in ["plans.json", "instruction.json"]:
                assert read(root / name) == read(DATA / "plans" / tag / str(c) / name)
            results = read(root / "scores.json")["details"]
            expected = 8 if tag == "jc" else 5
            assert len(results) == expected
            audit = [[] for _ in range(expected)]
            if tag == "jc":
                for line in open(root / "audit.jsonl"):
                    t, i, ob = json.loads(line)
                    audit[i].append((t, {k: (b, xyz[2]) for k, b, xyz in ob}))
            for r in results.values():
                assert not r.get("error")
                i = int(r["layout_id"])
                row = dict(
                    task=tag,
                    card=c,
                    layout=i,
                    split=split_map.get((c, i), "unknown") if tag == "jc" else "unknown",
                    score=r["score"] * 100,
                    win=int(r["success"]),
                    objects=0,
                    lift=0,
                    correct=0,
                    wrong=0,
                )
                if tag == "jc":
                    trace = audit[i]
                    first, last = trace[0][1], trace[-1][1]
                    row["objects"] = len(first)
                    for k, (_, z) in first.items():
                        row["lift"] += int(
                            any(state[k][1] - z > 0.03 for _, state in trace)
                        )
                        row["correct"] += int(last[k][0] == int(k[3]))
                        row["wrong"] += int(last[k][0] not in (-1, int(k[3])))
                rows.append(row)
            with np.load(root / "routing.npz") as z:
                meta, x = z["meta"], z["prob"].astype(float)
            assert x.shape == (len(meta), 4, 3, 16, 4) and np.allclose(
                x.sum(-1), 1, atol=1e-5
            )
            for split in ["seen", "unseen", "unknown"]:
                mask = np.array([
                    (split_map.get((c, int(i)), "unknown") if tag == "jc" else "unknown") == split
                    for i in meta[:, 0]
                ], dtype=bool)
                if not mask.any():
                    continue
                for layer in range(3):
                    y = x[mask, :, layer].reshape(-1, 4)
                    routing.append(
                        dict(
                            task=tag,
                            card=c,
                            split=split,
                            layer=layer + 1,
                            count=len(y),
                            **{f"w{j + 1}": v for j, v in enumerate(y.mean(0))},
                        )
                    )
        for split in ["seen", "unseen", "unknown"]:
            a = [r for r in rows if r["task"] == tag and r["split"] == split]
            if a:
                print(
                    tag,
                    split,
                    len(a),
                    "mean score",
                    np.mean([r["score"] for r in a]),
                    {
                        k: sum(r[k] for r in a)
                        for k in ["win", "objects", "lift", "correct", "wrong"]
                    },
                )
    for name, table in [("metrics", rows), ("routing", routing)]:
        with open(p / (name + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    summarize(RUN)
