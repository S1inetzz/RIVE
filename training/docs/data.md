# Cached stage format

Use one numeric NumPy archive per instruction stage. Let N be the number of observed action chunks, from 1 through 12. Each chunk covers eight control steps. Values must be finite. Use float32 unless noted. The reader disables pickle.

| Field | Shape | Meaning |
| --- | --- | --- |
| actions | N × 8 × 14 | Raw joint targets, left then right, six joints and a gripper per arm |
| joints | (N+1) × 14 | Joint states at chunk boundaries, including the terminal observation |
| target | (N+1) × 3 | Supervised object center at each boundary in world meters |
| observations | N × 11016 | Two 132-value tracks followed by 10752 language features. Each track starts with XYZ and confidence, followed by a 128-value descriptor |
| tokens | N × 588 × 3072 | Cached visual tokens. Float16 storage is supported |
| language | 12 × 3584 | Stage instruction embeddings |
| flags | 4 | Binary success, active object, reference required, classification task, in that order |
| evidence | 4 × 3 | Observed start, observed end, correct reference and alternative reference positions in world meters |

The final state supervises completion. Only the first N states enter the policy. For a stage without a reference, clear the reference flag and supply finite placeholders for unused reference rows. Use the classification flag for classification-specific grasp thresholds. For a non-object stage, clear both object and reference flags. An unsuccessful stage still contributes completion supervision.

## Build a file from an upstream encoder

The shapes above are the interface to your data pipeline. The example assumes your arrays are already aligned in time. Do not use future observations to construct input features.

```python
from pathlib import Path
import numpy as np

def save_stage(directory, name, actions, joints, target, tracks,
               language_context, tokens, language, flags, evidence):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n = len(actions)
    observations = np.concatenate(
        (tracks.reshape(n, 264), language_context.reshape(n, 10752)), axis=1
    )
    with (directory / f"{name}.npz").open("xb") as stream:
        np.savez(stream, actions=actions, joints=joints, target=target,
                 observations=observations, tokens=tokens, language=language,
                 flags=np.asarray(flags, dtype=np.uint8), evidence=evidence)
```

For a working synthetic example, see `mock()` and `smoke()` in [stages.py](../D-train/stages.py). The portable reader converts features to float32. It computes per-joint mean, population standard deviation with a floor of 1e-5, and min/max across the input directory. Keep evaluation examples separate. The portable trainer uses AdamW with learning rate 0.0001, weight decay 0.005 and gradient clipping at 1.0.

## Classification layouts

[Scene sampling](../A-data/generate_classification.py) expects the RoboDojo asset tree with `Eval_Layout/RoboDojo/arx_x5/{0,1,2}` and `Object/RoboDojo/Rigid`. Each numbered folder must provide classification JSON files 0–54. Files 50–54 supply object templates and background settings. The sampler draws three categories, selects two or three instances per category, resamples XY and checks the transformed bounding boxes.

Random seeds 31001 and 31002 produce 50 scenes each. The generator rejects duplicate sorted XY signatures rounded to millimeters across generated scenes and all 165 source layouts. This check measures position overlap. It does not establish novel asset identities, visual novelty or physics stability. Validate the scenes in the simulator before collecting demonstrations.

The output contains `groups.json` and four worker folders. Each manifest row gives the generator seed, index within the seed and object count. Worker-local JSON files use indices 0–24 beneath `Eval_Layout/RoboDojo/arx_x5/0`. The directory named 0 is the simulator lookup slot. Preserve the manifest and the original seed/index when recording demonstrations. Use a new output folder for each generation.

For split-aware reporting, set `RIVE_TRAIN_LAYOUTS` to the directory containing the matching manifest and worker folders. The reporter joins it to the base classification records by seed and index and compares position signatures. Missing evidence yields `unknown`. A mismatched record raises an error. Recovery trajectories should be derived from the same base records. The report does not audit extra training sources or infer stacking splits.
