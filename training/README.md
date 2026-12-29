# RIVE · Training

[中文](README.zh-CN.md) · [Stage format](docs/data.md) · [Reference pipeline](docs/reference.md)

This directory contains the training method for the RIVE recurrent policy. The policy predicts eight 14-dimensional joint targets per observation. It combines two object tracks, visual tokens, language and dual-arm proprioception. Each of three planner blocks uses one shared expert and four softly routed experts.

The code here is independent of the inference API in the repository root. It uses the repository's MIT license. External assets and models remain subject to their own terms.

## Try it on CPU

Run from this directory with Python 3.10 or 3.11 in a fresh environment.

```bash
python -m pip install -r requirements.txt
python main.py verify
python main.py check
python main.py test
python main.py bridge
```

The checks verify the source manifest, evaluate ten loss terms on synthetic features, compare recurrent and batched predictions, probe gradients and test three simulator message exchanges. They require no weights, model downloads or simulator. They perform no optimizer updates. The printed loss is a diagnostic, not a benchmark.

## Follow one training stage

1. [Stage reader](D-train/stages.py) loads cached features and converts 14 joint readings into a 38-dimensional state using forward kinematics.
2. [Policy](C-policy/policy.py) conditions the first observation on the stage instruction. The [planner](C-policy/planner.py) updates 16 memory slots of width 256 and produces an action chunk.
3. [Objective](D-train/objective.py) supervises motion, spatial relationships, gripper state, future motion, completion, routing and outcome verification.
4. [Joint trainer](D-train/fit.py) mixes eight stacking stages and four classification stages per batch, including recovery samples. It uses mixed precision, staged feature transfers and CUDA graphs.

## Train with your own cached stages

Prepare one NPZ per stage using the [schema and example](docs/data.md). Supply only training examples. Set the output path to a new directory.

```bash
python main.py validate ./data/stages
python main.py train ./data/stages ./runs/member0 --steps 1000 --device cuda --seed 971
```

The portable trainer initializes one policy randomly, samples one stage per step and saves `policy.pt` and `stats.pt`. CPU is the default. The joint trainer uses different initialization, batching and scheduling. Both call the same objective. A single policy file alone cannot run the full visual executor.

## Generate classification scenes

```bash
python main.py layouts /path/to/RoboDojo/Assets ./data/train-layouts
```

This produces scene JSONs and a worker manifest. Demonstrations, visual feature extraction and rollout collection are separate steps. See [layout sampling and checks](docs/data.md#classification-layouts).

## Scope

This is a method release. The joint training and simulation adapters require compatible external caches, initial states, models, plans and a configured RoboDojo environment. No weights, demonstrations, proprietary assets or experiment results are bundled. No model has been retrained or evaluated on the generated split for this release. Do not attribute existing scores to this split.

For the accelerated pipeline, see [external inputs and commands](docs/reference.md). Run `python main.py --help` for all commands.
