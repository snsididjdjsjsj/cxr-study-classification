# Study-level chest X-ray classification

[中文首页](../README.md) · [Experiment data](ablation.json) · [Data and CLI examples](usage.md)

A chest X-ray study can contain a single frontal image or several projections. This PyTorch pipeline produces ten probabilities per study. A shared ConvNeXt V2 encoder and a class-specific residual attention head score each image. The model averages logits across images **before** applying a sigmoid. All studies contribute one row to evaluation.

## Does removing views during training help single-image studies?

We compared a full-view control with a model trained to keep one random image with probability 0.5 on multi-image studies. Both runs used the same CXR-LT pretrained initialization, seed, 512 px input and four-epoch schedule.

![Changes in macro AUROC with 95% paired patient bootstrap intervals](ablation.svg)

The point estimate across 859 validation studies from 228 patients rose from 0.82959 to 0.83398. The 95% interval for the difference included zero. Only the multi-image subgroup had an interval entirely above zero. The original hypothesis about single-image studies remained unsupported.

The analysis uses 2,000 paired patient bootstrap draws and equal weighting across ten labels. Each draw keeps a patient's studies together within the subgroup. These exploratory intervals capture sampling variation conditional on two trained models. They do not capture training variability or establish a subgroup interaction.

## Run locally

From the repository root with Python 3.12, run

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
```

The CPU demo generates geometric patterns, trains a small CNN, reloads a SafeTensors checkpoint and checks all 160 validation probabilities. Choose a fresh directory for another run with `--out runs/demo2`.

The public pipeline simplifies the training schedule and model selection. Historical metrics were recomputed from archived predictions. No patient data, pretrained weights or individual predictions are distributed. Pretraining overlap with the validation cohort has not been independently ruled out. This is research code with no clinical validation.
