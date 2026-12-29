"""Source integrity and input checks for the research runners."""
import hashlib
import json
from paths import DATA, ROOT, WEIGHTS, POLICY, RUN, MODELS, TMP, SHARDS


def verify():
    manifest = json.loads((ROOT / "tools/checksums.json").read_text())
    for name, expected in manifest.items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Source differs from the release: {name}")
    print(f"PASS | {len(manifest)} source files")


def require(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing external input: {path}")


def preflight(round_no, card):
    require(WEIGHTS / "stats.pt")
    require(WEIGHTS / "geometry.npz")
    if round_no is not None:
        previous = WEIGHTS / "init" if round_no == 1 else RUN / "1"
        require(previous / f"policy{card}.pt")
        require(WEIGHTS / "init" / f"rng{card}.pt")
        dest = RUN / str(round_no) / f"policy{card}.pt"
        if dest.exists():
            raise FileExistsError(f"Use a new run name: {dest}")
        for d in ("stack_a", "stack_b"):
            files = sorted((DATA / d).glob("?/f*.pt"))
            if len(files) != 120:
                raise ValueError(f"Expected 120 feature packs in {DATA / d}")
            for f in files:
                require(f.with_name("b" + f.stem[1:] + ".npz"))
                for i in range(4):
                    require(DATA / "tracking" / f"cam{i}_{d}_{f.parent.name}_{f.stem}.pt")
        for rd in range(round_no + 1):
            root = DATA / (f"recovery/{rd}" if rd else "classification")
            files = sorted((root / ("cache" if rd else "features")).glob("*.pt"))
            if not files or (not rd and len(files) != 600):
                raise ValueError(f"Unexpected stage cache count in {root}: {len(files)}")
            for f in files:
                require(root / "features" / f.name)
                require(root / "cache" / f.name)
                require(root / ("roll" if rd else "records") / (f.stem + ".npz"))
    else:
        for p in [TMP / "work", TMP / "full/bin/python", SHARDS / "shard1",
                  SHARDS / "slice2", WEIGHTS / "grounding/projection.pt"]:
            require(p)
        for folder in ("vae", "text_encoder"):
            require(MODELS / "Qwen-Image-Edit" / folder)
        for folder in ("processor", "tokenizer", "scheduler", "transformer/config.json"):
            require(MODELS / "Qwen-Image-Edit-2511" / folder)
        for i in range(4):
            require(POLICY / f"policy{i}.pt")
            for prefix in ("vision/model", "vision/cal", "grounding/head", "wrist/fine"):
                require(WEIGHTS / f"{prefix}{i}.pt")
        for tag, count in (("jc", 8), ("jl", 5), ("jn", 5)):
            require(DATA / "layouts" / tag / str(card) / "Eval_Layout/RoboDojo/arx_x5/0")
            for name in ("plans.json", "instruction.json"):
                path = DATA / "plans" / tag / str(card) / name
                require(path)
                rows = json.loads(path.read_text())
                if len(rows) != count or not all(rows):
                    raise ValueError(f"Expected {count} nonempty entries in {path}")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("The reference runners require CUDA with BF16 support.")
