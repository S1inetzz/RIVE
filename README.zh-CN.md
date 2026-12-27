# RIVE 推理与权重

<div align="center">

| <img src="assets/SYSU.svg" width="60" alt="SYSU"> | <img src="assets/BUAA.svg" width="60" alt="BUAA"> |
| :---: | :---: |
| **Pengfei Wei** | **Yangen Zhang** |
| 中山大学 | 北京航空航天大学 |
| [weipf@mail2.sysu.edu.cn](mailto:weipf@mail2.sysu.edu.cn) | [sy2505311@buaa.edu.cn](mailto:sy2505311@buaa.edu.cn) |

</div>

RIVE 将三路 RGB 图像、双臂关节状态和分阶段自然语言指令转换为动作序列。本包提供单环境执行器，支持普通叠放、语言叠放和语言分类。你可以直接提供阶段指令，也可以将上层规划器生成的指令列表传给执行器。包内不含上层规划器、仿真器或训练流程。

## 快速开始

建议使用 Linux、Python 3.10 和支持 BF16 的 NVIDIA GPU。参考环境为单张 A100 80 GB。解压合并包后进入 README 所在目录。若分开下载源码与权重，在源码目录运行 `unzip -o /path/to/RIVE-weights.zip`，使 weights 与 rive 同级。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python check.py
```

自检会核对权重校验值、相机标定并在 CPU 上运行四个策略成员。完整推理还需要两个 Qwen 模型的指定组件。已有模型时，将 RIVE_MODELS 指向包含这两个模型目录的父目录即可。首次下载可以运行以下命令。

```bash
export RIVE_MODELS="$PWD/models"
hf download Qwen/Qwen-Image-Edit --include 'text_encoder/*' 'vae/*' --local-dir "$RIVE_MODELS/Qwen-Image-Edit"
hf download Qwen/Qwen-Image-Edit-2511 --include 'processor/*' 'tokenizer/*' 'scheduler/*' 'transformer/*' --local-dir "$RIVE_MODELS/Qwen-Image-Edit-2511"
CUDA_VISIBLE_DEVICES=0 python example.py
```

默认示例使用合成输入，只验证接口和输出形状。请勿将示例输出发送至机器人。模型依赖 RoboDojo ARX-X5 的相机标定和关节约定。

## 接入环境

```python
from rive import RIVE

agent = RIVE()
agent.reset(["Move the red block to the center.",
             "Stack the blue block on the red block."],
            task="stack_blocks_by_language")
actions, stage = agent.step(rgb, joints)
```

每局开始调用一次 reset。每次 step 按头部、左腕、右腕顺序传入三路 uint8 RGB 图像，形状为 (3, 480, 640, 3)，也支持预处理后的 (3, 448, 448, 3)。joints 为长度 14 的向量，依次是左臂六个关节、左夹爪、右臂六个关节和右夹爪。

actions 的形状是 (8, 14)，每一行按输入关节顺序给出目标位置。执行完一段动作后再传入最新观测。stage 为从零开始的阶段编号，任务终止由环境判断。每个实例串行处理一个环境。默认启用加速，可用 RIVE(fast=False) 关闭。

任务名可取 stack_blocks、stack_blocks_by_language 或 classify_objects_by_language。分类任务会启用目标选择与近抓腕部修正。

## 离线回放

运行 `python example.py --input episode.npz --output result.npz`。输入包含增加时间维度的 rgb、joints，以及一维 Unicode 字符串数组 instructions。可选字段 task 为 Unicode 标量。输出包含动作数组 actions 和阶段编号数组 stage。输入文件应使用普通数组，无需 pickle。

第三方模型请按各自的使用条款获取。当前发布草稿未指定 RIVE 代码和权重的许可证。
