"""RIVE command-line interface."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
for folder in ("A-data", "B-vision", "C-policy", "D-train", "E-eval", "F-sim", "tools"):
    sys.path.insert(0, str(ROOT / folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("check", help="CPU self-test with synthetic features")
    sub.add_parser("test", help="test gradients, data validation and splits")
    sub.add_parser("verify", help="verify source checksums")
    sub.add_parser("bridge", help="test simulator transport on loopback")
    sub.add_parser("policy", help="test externally supplied ensemble weights")
    layout = sub.add_parser("layouts", help="sample 100 classification scenes")
    layout.add_argument("assets", type=Path)
    layout.add_argument("output", type=Path)
    for name in ("validate", "train"):
        p = sub.add_parser(name, help=f"{name} on cached stage files")
        p.add_argument("data", type=Path)
        if name == "train":
            p.add_argument("output", type=Path)
            p.add_argument("--steps", type=int, required=True)
            p.add_argument("--device", default="cpu")
            p.add_argument("--seed", type=int, default=971)
    for name in ("reference", "eval", "report"):
        p = sub.add_parser(name, help=f"{name} with external research assets")
        p.add_argument("run")
        if name != "report":
            p.add_argument("--card", type=int, choices=range(4), required=True)
        if name == "reference":
            p.add_argument("--round", type=int, choices=(1, 2), required=True)
            p.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    cmd = args.command
    if not cmd:
        return parser.print_help()
    if cmd in ("check", "test", "bridge", "policy", "reference", "eval", "report") and not __debug__:
        parser.error("Run without -O to keep validation enabled.")
    if cmd == "test":
        return runpy.run_path(str(ROOT / "tools/test_training.py"), run_name="__main__")
    if cmd == "verify":
        from check import verify
        return verify()
    if cmd == "layouts":
        from generate_classification import write
        return write(args.assets, args.output)
    if cmd in ("check", "validate", "train"):
        from stages import execute
        return execute(args)
    if cmd in ("policy", "bridge"):
        return runpy.run_path(str(ROOT / "tools" / f"test_{cmd}.py"), run_name="__main__")
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("Use a single run name.")
    os.environ["RIVE_RUN"] = args.run
    from paths import RUN, TMP
    if cmd == "report":
        from report import summarize
        return summarize(RUN)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.card)
    os.environ["RIVE_SIM"] = str(TMP)
    from check import preflight
    if cmd == "reference":
        if args.steps <= 10:
            parser.error("Reference training needs at least 11 steps to save a checkpoint.")
        preflight(args.round, args.card)
        target = ROOT / "D-train/fit.py"
        sys.argv = [str(target), str(args.card), str(args.round), str(args.steps)]
    else:
        preflight(None, args.card)
        target = ROOT / "E-eval/evaluate.py"
        sys.argv = [str(target), str(args.card)]
    RUN.mkdir(parents=True, exist_ok=True)
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
