# Joint training and simulation

The reference trainer starts from an initialized policy and consumes precomputed demonstration features. The portable command in the [README](../README.md) is the entry point for training without those assets. The reference runner expects Linux, CUDA with BF16 support, substantial host memory and GPU memory for cached tokens. It assigns one process to one physical GPU. A complete ensemble has four independently trained members.

## Paths

Set environment variables before launching. Relative overrides resolve against the working directory. Use absolute paths when starting the simulator.

| Variable | Default under training/ | Contents |
| --- | --- | --- |
| RIVE_DATA | data | Feature packs, tracking caches, plans and layouts |
| RIVE_WEIGHTS | weights | Initial states, statistics, calibration and inference heads |
| RIVE_RUNS | runs | Per-run checkpoints and simulation logs |
| RIVE_POLICY | weights/policy | Four policy state dictionaries for evaluation |
| RIVE_MODELS | models | Local Qwen-Image-Edit and Qwen-Image-Edit-2511 components |
| RIVE_SHARDS | models/shards | Two safetensors files named shard1 and slice2 for the 15-layer visual encoder |
| RIVE_SIM | simulator | A prepared RoboDojo work tree and Python environment |

## Research cache contract

The exact tensor indexing lives in [fit.py](../D-train/fit.py). [Preflight](../A-data/check.py) checks file presence and pack counts before loading large tensors. Only load caches from trusted sources.

- Each of `stack_a` and `stack_b` contains 120 feature packs matching `?/f*.pt`. The tuple contains visual tokens, observation features, two auxiliary entries and language embeddings. Tokens have shape (38, 5, 588, 3072) and observation features (38, 5, 10812). The corresponding `b*.npz` contains states, pos, a, good, order and layout. The trainer builds four segments with boundaries 0, 10, 22, 34 and 38.
- For each pack supply four aligned tracker files in `tracking/cam{0..3}_{stack_a|stack_b}_{folder}_{stem}.pt`. The stem includes the leading f. The code expects 1200 distinct layout/order pairs across both pools.
- Supply 600 base records as matched triples under `classification/features/*.pt`, `classification/cache/*.pt` and `classification/records/*.npz`. Match files by stem. Feature tuples hold tokens, language context, language embeddings and annotations. An annotation contains start, end, target index, basket index, relay flag, success, text, source and rank. Cache tuples hold resolved tracks, terminal tracks, stage embeddings and auxiliary metadata. Records hold q, pos, a and cats. Include layout metadata for split checks.
- Each `recovery/{round}` has the same features and cache structure with `roll` in place of records. The sampler expects positive recovery stages and at least 51 direct failure examples overall. Round 2 also consumes round 1 recovery data. Generating these packs from raw demonstrations requires your own collection and encoding pipeline.
- Provide `weights/stats.pt` with mean, standard deviation, lower and upper action bounds, plus `weights/geometry.npz` with K and ext camera arrays. Round 1 reads `weights/init/policy{card}.pt` and expands two routed experts into four. Both rounds read the corresponding CPU RNG state `weights/init/rng{card}.pt`. Final inference weights are not a substitute for this initialization.

## Run a member

```bash
python main.py reference experiment01 --round 1 --card 0 --steps 3000
python main.py reference experiment01 --round 2 --card 0 --steps 3000
```

Use cards 0 through 3 for the four members. Each member loads its own previous round. The runner refuses to replace an existing member checkpoint at startup. Outputs are stored as `runs/experiment01/{round}/policy{card}.pt`. The batch contains eight stacking stages, three base classification stages and one recovery stage. The verifier also samples four failure examples. The reference optimizer uses three learning rates and decays them at 70% and 91% of the schedule.

## Compatibility check

With the existing inference bundle unpacked separately, set `RIVE_WEIGHTS` to its weights directory and run `python main.py policy`. The executor accepts a full state dictionary or one missing exactly the training-only physical and future prediction heads. Their outputs are unused for action selection. The joint trainer still requires a compatible initialization checkpoint.

## Optional closed-loop evaluation

Install `requirements-eval.txt` in a compatible CUDA environment. Provide a RoboDojo checkout configured for ARX-X5 in `$RIVE_SIM/work` with its own interpreter at `$RIVE_SIM/full/bin/python`. The simulator must expose the env and src.eval_client modules used by [the adapters](../F-sim/). The inference environment needs the heads listed by preflight, the Qwen text encoder and VAE, the 2511 tokenizer, processor, scheduler and transformer config, plus the two encoder shards. The [image editor](../B-vision/image_edit.py) specifies the exact component loading procedure.

Each task has four worker folders under `data/layouts/{jc,jl,jn}/{card}/Eval_Layout/RoboDojo/arx_x5/0`. Supply matching `data/plans/{tag}/{card}/instruction.json` and `plans.json`. The first is a list of environment instructions and the second is a list of lists of stage commands in the same order. The adapter expects eight classification environments (jc), five language stacking environments (jl) and five plain stacking environments (jn) per card. These are evaluation inputs, separate from the layout generator output.

```bash
export RIVE_POLICY="$PWD/runs/experiment01/2"
for card in 0 1 2 3; do
    python main.py eval eval01 --card "$card" || exit 1
done
python main.py report eval01
```

Choose a fresh evaluation name for a new model. Completed task shards are skipped on resume. The report writes metrics.csv and routing.csv under the evaluation run. See [split labels](data.md#classification-layouts). This adapter checks a fixed worker suite. It does not reproduce a larger benchmark by itself.
