# RIVE 训练方法

[English](README.md) · [数据格式与示例](docs/data.md) · [联合训练和仿真接口](docs/reference.md)

本目录介绍如何用缓存的视觉与语言特征训练 RIVE 策略。每次观测包含两条物体轨迹、视觉 token、语言信息和双臂本体状态。策略一次预测 8 步动作，每步包含 14 个关节目标。

训练代码与仓库根目录的推理 API 独立，沿用仓库的 MIT 许可证。外部模型和仿真资产遵循各自的许可条款。

## 先在 CPU 上验证

进入本目录，建议使用独立的 Python 3.10 或 3.11 环境。

```bash
python -m pip install -r requirements.txt
python main.py verify
python main.py check
python main.py test
python main.py bridge
```

这些命令依次检查源码校验值、合成输入下的前向计算与十项损失、梯度和数据接口、三种任务的通信过程。无需下载权重或启动仿真器，也不会更新参数。自检输出的损失值只用来检查计算是否正常。

## 阅读顺序

| 文件 | 重点 |
| --- | --- |
| [stages.py](D-train/stages.py) | 从单个阶段的缓存构造监督信号，将 14 维关节状态转换为 38 维本体特征 |
| [policy.py](C-policy/policy.py) | 用阶段首帧和语言指令构造条件，输出动作、记忆和辅助预测 |
| [planner.py](C-policy/planner.py) | 三层规划器，每层含一个共享专家和四个软路由专家，跨帧更新 16 个 256 维记忆向量 |
| [objective.py](D-train/objective.py) | 动作、几何、抓取、未来运动、阶段完成、专家路由和结果验证等监督信号 |
| [fit.py](D-train/fit.py) | 每批混合 8 个叠放阶段与 4 个分类阶段，含恢复样本，并使用混合精度和 CUDA Graph |

## 用自己的特征训练

按[数据格式](docs/data.md)准备每个阶段对应的 NPZ 文件。只把训练样本放进输入目录，输出路径应为尚未创建的目录。

```bash
python main.py validate ./data/stages
python main.py train ./data/stages ./runs/member0 --steps 1000 --device cuda --seed 971
```

便携入口从随机初始化开始，每步抽取一个阶段，保存单个策略的 `policy.pt` 与归一化统计 `stats.pt`。省略 `--device` 时使用 CPU。两种训练入口共用损失函数，初始化、批次采样和学习率调度有所不同。仅凭单个策略文件无法运行完整视觉执行器。

## 生成物体分类布局

```bash
python main.py layouts /path/to/RoboDojo/Assets ./data/train-layouts
```

得到 4 组共 100 个布局和分组清单。生成布局后仍需在仿真器中采集示范并提取特征。详细规则见[分类布局](docs/data.md#classification-layouts)。

## 发布范围

本目录公开训练方法和接口，不附带权重、训练示范、特征缓存、仿真资产或实验结果。原始联合训练和闭环评测需要额外的初始状态、模型、任务指令与 RoboDojo 环境，见[运行说明](docs/reference.md)。本次发布未在新生成的布局上重新训练或评测，既有成绩不能作为该划分的结果。
