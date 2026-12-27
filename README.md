# RIVE · Can Image Editors Learn to Act Across Worlds?

<div align="center">

| <img src="assets/SYSU.svg" width="60" alt="SYSU"> | <img src="assets/BUAA.svg" width="60" alt="BUAA"> |
| :---: | :---: |
| **Pengfei Wei** | **Yangen Zhang** |
| Sun Yat-sen University | Beihang University |
| [weipf@mail2.sysu.edu.cn](mailto:weipf@mail2.sysu.edu.cn) | [sy2505311@buaa.edu.cn](mailto:sy2505311@buaa.edu.cn) |

</div>

**Edit-to-Action (E2A)** | Inference for RoboDojo ARX-X5

RIVE maps three RGB views, robot joints and an ordered list of natural-language instructions to chunks of eight joint targets. It tracks objects across frames, checks stage completion and averages four recurrent policies. This distribution contains the executor. Supply stage instructions yourself or from an external planner. No online MLLM, simulator, demonstrations or training pipeline is needed by the Python API.

## Setup

Use Linux, Python 3.10 and a BF16-capable CUDA GPU. Reference hardware is a single A100 80 GB. Run from the directory containing this file.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
# For the code-only archive, unpack RIVE-weights.zip here first.
sha256sum -c WEIGHTS.sha256
python check.py
```

The native RIVE weights include four policies, four trackers with calibration, the grounding ensemble and projection, wrist refiners, camera matrices and action statistics. Set RIVE_WEIGHTS before importing rive to override the default ./weights folder.

### Frozen image editor

Obtain the upstream models separately under their own terms. Use [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) for the text encoder and VAE and [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) for the transformer and processing components. Keep the original directory names and safetensors index. The loader reads only tensors needed through transformer block 15.

```bash
export RIVE_MODELS="$PWD/models"
hf download Qwen/Qwen-Image-Edit --include 'text_encoder/*' 'vae/*' --local-dir "$RIVE_MODELS/Qwen-Image-Edit"
hf download Qwen/Qwen-Image-Edit-2511 --include 'processor/*' 'tokenizer/*' 'scheduler/*' 'transformer/*' --local-dir "$RIVE_MODELS/Qwen-Image-Edit-2511"
CUDA_VISIBLE_DEVICES=0 python example.py
```

The example uses artificial inputs only to check execution. Never send smoke-test outputs to a robot. Use the calibrated RoboDojo scene and its joint conventions for evaluation.

## Integrating the controller

```python
from rive import RIVE

agent = RIVE()  # fast=False disables CUDA graph optimizations
agent.reset(["Place the red block at the center of the table.",
             "Stack the blue block on the red block."],
            task="stack_blocks_by_language")
# At each decision boundary, get the latest observation from your environment.
actions, stage = agent.step(rgb, joints)
```

- **rgb** is a uint8 RGB array of shape (3, 480, 640, 3), ordered head, left wrist, right wrist. Pre-resized (3, 448, 448, 3) observations also work.
- **joints** is a finite float32 vector of length 14 in RoboDojo order. Each arm contributes six joints followed by its gripper, left arm first.
- **actions** contains eight absolute targets in the same 14-dimensional order. Apply the chunk before reading the next observation. **stage** is a zero-based index. The environment determines episode termination.
- Call reset for each new episode. Use one worker per stream and call step serially. Choose stack_blocks, stack_blocks_by_language or classify_objects_by_language. The last task enables additional grounding and wrist refinement.

For offline replay use `python example.py --input episode.npz --output result.npz`. The input contains rgb and joints with an extra leading time axis, a 1-D Unicode array named instructions and an optional Unicode scalar task. Output arrays are actions and stage. No pickled objects are required.

## Distribution

Publish the code and weights separately if desired. The repository ignores local model files. Third-party backbones remain separate. No license grant for RIVE is specified in this draft.
