"""Single-stream offline example. Without --input, run a synthetic smoke test."""
import argparse
from pathlib import Path
import numpy as np
from rive import RIVE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    task = "stack_blocks_by_language"
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            rgb, joints = data["rgb"], data["joints"]
            instructions = data["instructions"].tolist()
            if "task" in data:
                task = data["task"].item()
    else:
        rgb = np.full((2, 3, 480, 640, 3), 128, dtype=np.uint8)
        joints = np.zeros((2, 14), dtype=np.float32)
        instructions = ["Stack the blue block on the red block."]
    if not len(rgb) or len(rgb) != len(joints):
        parser.error("Expected equal, nonzero numbers of frames and joint states")
    agent = RIVE(fast=not args.eager)
    agent.reset(instructions, task)
    actions, stages = [], []
    for frame, state in zip(rgb, joints, strict=True):
        chunk, stage = agent.step(frame, state)
        if chunk.shape != (8, 14) or not np.isfinite(chunk).all():
            raise RuntimeError("Invalid action chunk")
        actions.append(chunk)
        stages.append(stage)
    print("actions", np.shape(actions), "stages", stages)
    if args.output:
        with args.output.open("xb") as stream:
            np.savez(stream, actions=np.stack(actions), stage=np.array(stages))


if __name__ == "__main__":
    main()
