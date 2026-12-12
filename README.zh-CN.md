# CXR Study Classification

**多视角胸片的检查级多标签分类** · [English](README.md) · [数据与训练](docs/usage.md) · [实验记录](docs/experiments.md) · [CPU 测试](https://github.com/snsididjdjsjsj/cxr-study-classification/actions/workflows/tests.yml)

一次胸片检查可能只有一张正位片，也可能同时包含正位、侧位等多张影像。这个项目把一次检查（Study）作为一个样本，输出 10 个独立概率。无论有几张图，每次检查在评价中只占一行。

## 训练时少看一张图，能让模型更擅长单图检查吗？

在同一组 859 次检查上，训练时以 50% 概率将多图检查随机缩减到一张，整体 Macro-AUROC 从 **0.82959** 升到 **0.83398**。分组后，单图组没有观察到改善，多图组提高了 **0.01265**。只有多图组的差值区间完全高于零。

![按患者配对重采样的差值图。整体增加 0.00439，单图减少 0.00186，多图增加 0.01265。](docs/ablation.svg)

这组结果来自历史验证预测的配对复算。两个模型都使用 CXR-LT 预训练初始化，推理时采用相同的视角处理。区间反映患者抽样变动，未覆盖训练随机性。[查看实验设计与局限](docs/experiments.md) · [汇总数据 JSON](docs/ablation.json)

多图组增益减去单图组增益为 **+0.01450**。用同一批患者重采样估计的 95% 区间为 [+0.00302, +0.02992]。该分析为事后探索，无法排除病例构成差异。

[七页英文技术报告](output/pdf/cxr-study-report.pdf) · [公开复现实验](docs/reproduction.md) · [完整对照记录](docs/results.md)

## 本地运行

Python 3.12，在仓库根目录执行。安装依赖后，示例可离线运行，仅使用 CPU 和程序生成的几何图案。

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
```

示例训练一个小型卷积网络，保存最佳权重，重新加载并逐项核对 16 次检查的 160 个预测值。成功时会显示 `Replay matched all 16 studies and 10 labels`。重复运行请指定新目录，例如 `python -m src.demo --out runs/demo2`。

首次执行 `python -m experiments.chestmnist` 会从 Zenodo 下载并校验公开数据。两个损失函数在相同三个随机种子下训练，14 类测试 Macro-AUROC 均值分别为 BCE 0.64495 和非对称损失 0.66094。这个单图基准用于验证损失函数的表现，不支持多视角效果的结论。

## 从影像到检查

| 环节 | 设计与实现 |
| --- | --- |
| [样本组织](src/data.py) | 按患者隔离训练与验证，核对检查 ID 和影像路径。仅在训练阶段随机减少视角。 |
| [模型](src/model.py) | 共享 ConvNeXt V2 编码器。每个类别独立计算空间注意力，作为全局平均池化的残差。 |
| [训练和推理](src/pipeline.py) | 对同一次检查的图像 logits 取均值，再做多标签学习或 sigmoid 推理。训练和重放使用相同的模型定义。 |
| [评价](src/study_metrics.py) | 按检查 ID 对齐两张表，计算十个类别等权的 Macro-AUROC。缺失、重复、单值类别会触发错误。 |
| [对照分析](src/compare.py) | 两个模型使用同一批重采样患者，保留每名患者在相应分组内的全部检查，估计差值区间。 |

[使用自己的数据](docs/usage.md) · [T4 部署计时](docs/experiments.md#t4-部署计时)

仓库提供研究代码和汇总结果。原始影像、逐例标签、患者信息、历史预测与训练权重均未分发。合成示例只检验工程流程。本项目未经临床验证，不用于诊断。
