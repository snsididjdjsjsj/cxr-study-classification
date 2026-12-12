# 数据与训练

[首页](../README.md) · [模型](../src/model.py) · [实验记录](experiments.md)

## 检查清单

准备已获授权、去标识化的 8 位灰度或 RGB 图像。每份 JSONL 清单一行代表一次检查，影像路径相对于清单所在目录。以下为虚构的格式示例。

```json
{"study_id":"s-01","patient_id":"p-01","images":["images/a.png","images/b.png"],"labels":[0,0,0,0,0,0,1,0,1,0]}
{"study_id":"s-02","patient_id":"p-02","images":["images/c.png"],"labels":[0,0,0,0,0,0,0,0,0,1]}
```

`labels` 顺序与输出的 `class_1` 到 `class_10` 一一对应。

| 编号 | 标签 | 编号 | 标签 |
| ---: | --- | ---: | --- |
| 1 | Enlarged Cardiomediastinum | 6 | Cardiomegaly |
| 2 | Pneumothorax | 7 | Atelectasis |
| 3 | Consolidation | 8 | Lung Opacity |
| 4 | Pneumonia | 9 | Pleural Effusion |
| 5 | Edema | 10 | No Finding |

历史实验将标注中列出的类别记为 1，其余记为 0。未列出不能解释为临床排除。自己的数据如包含未知或不确定标签，先明确处理规则。预测时可以省略 `labels`。

- 训练和验证集按患者划分。读取器检查两份清单的患者、检查和已解析图像路径是否重叠，无法识别复制后重命名的图像。
- 每个验证类别都需要正负两种取值。上面两行仅说明格式，可直接运行的样本由 `python -m src.demo` 生成。
- 读取器将图像等比缩放、补边并归一化。训练增加随机裁剪和水平翻转。涉及左右侧标签时须先调整增强策略。DICOM 解析及窗宽窗位转换不在本项目范围内。

## 训练与预测

在仓库根目录运行。以下两条训练命令需要支持 CUDA 的 PyTorch，首次使用 `--pretrained` 时由 timm 下载默认权重。离线环境可去掉此选项，或改用 `--encoder <文件.safetensors>` 加载架构一致的本地 `backbone.*` 和可选 `bn.*` 参数。固定使用同一初始化比较，两组均按验证集整体 Macro-AUROC 保留最佳轮次。

```bash
python -m src.pipeline train --train data/train.jsonl --valid data/dev.jsonl --arch convnextv2_base --pretrained --device cuda --single-probability 0 --out runs/full
python -m src.pipeline train --train data/train.jsonl --valid data/dev.jsonl --arch convnextv2_base --pretrained --device cuda --single-probability 0.5 --out runs/thin
python -m src.pipeline predict --checkpoint runs/thin/best.safetensors --manifest data/holdout.jsonl --device cuda --out runs/thin/holdout.csv
```

`--batch-size` 按检查数计，`--image-batch` 控制每次编码器前向的图像数。训练时各块保留计算图，显存不足先降低检查批量。推理不会丢图。一个含两张图的检查输出一行，先对两组 logits 取均值，再逐类应用 sigmoid。

训练输出目录必须是新目录，推理也拒绝覆盖已有 CSV。`config.json` 记录配置，`history.json` 保存逐轮指标。`targets.csv`、`metadata.csv` 和 `predictions.csv` 含逐例信息，请保留在本地。

## 比较两个模型

下例复查选轮集上的表现。若要估计泛化效果，请提前固定模型，再对另一个患者隔离的留出集生成两份预测以及相应的目标和元数据。

```bash
python -m src.study_metrics --targets runs/full/targets.csv --predictions runs/full/predictions.csv --output runs/full/metrics.json
python -m src.compare --targets runs/full/targets.csv --metadata runs/full/metadata.csv --reference runs/full/predictions.csv --candidate runs/thin/predictions.csv --reps 2000
```

预测与目标 CSV 各含 `Study_id,class_1,…,class_10`，元数据 CSV 包含 `Study_id,Subject_id,n_images`。ID 作为字符串精确匹配。存在单值类别的分组无法计算十类 Macro-AUROC，程序会报错。重采样中单值类别的处理方式见[实验记录](experiments.md)。
