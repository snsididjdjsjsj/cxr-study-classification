# Multi-view chest X-ray classification

[Technical report · PDF](output/pdf/cxr-study-report.pdf) · [Experiments](docs/results.md) · [Reproduce on CPU](docs/reproduction.md) · [中文](README.zh-CN.md)

**Does training with fewer views help when only one image is available?** A chest radiograph classifier trained with random image removal scored slightly higher overall. The gain appeared in studies with multiple images. Single-image studies showed no clear improvement.

![Changes in macro AUROC. Overall +0.00439, single image -0.00186, multiple images +0.01265. Only the multi-image interval excludes zero.](docs/ablation.svg)

The two models shared initialization and training settings. For one model, half of multi-image training studies were reduced to one randomly selected image in expectation. Both models saw every available image at evaluation.

Across **859 studies from 228 patients**, ten-label macro AUROC changed from **0.82959 to 0.83398**. The overall 95% interval included zero. Since 64 patients contributed to both subgroups, a second analysis resampled the same patients in both groups. The difference in gains was **+0.01450** (95% interval +0.00302 to +0.02992). This exploratory contrast is conditional on one pair of trained models. Image count also varies with projection and case mix.

## Run the code

Use Python 3.12 in a fresh virtual environment at the repository root.

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
```

The offline demo creates geometric patterns, trains a small CNN and checks all 160 probabilities after reloading a SafeTensors checkpoint. For another run choose a fresh output directory with `--out runs/demo2`.

## A public experiment on real images

```bash
python -m experiments.chestmnist
```

This command downloads and verifies [ChestMNIST](https://zenodo.org/records/10519652), trains six small networks on CPU and writes per-label results. The comparison holds initialization and minibatch order fixed within each seed.

| Loss | Test macro AUROC | Test macro average precision |
| --- | ---: | ---: |
| Binary cross-entropy | 0.64495 | 0.08525 |
| Asymmetric loss variant | 0.66094 | 0.08947 |

Means across three seeds on the 14-label, single-image benchmark. This tests a separate question about the loss function. Testing the view-removal hypothesis requires actual multi-image studies. [Protocol and full scores](docs/reproduction.md)

## Inside the study pipeline

1. [Group images](src/data.py) by examination, reject patient overlap between splits and sample views during training.
2. [Encode each image](src/model.py) using a shared ConvNeXt V2 backbone and a class-specific residual attention head.
3. [Average logits within a study](src/pipeline.py) before applying the sigmoid. Each examination contributes one row to evaluation.
4. [Validate IDs and labels](src/study_metrics.py) and estimate [paired patient intervals](src/compare.py) and a [joint subgroup contrast](experiments/subgroups.py).

[Use your own data](docs/english.md) · [Five training variants and T4 latency](docs/results.md) · [Public aggregate evidence](docs/subgroups.json)

The historical study used CXR-LT initialization. Upstream pretraining overlap cannot be ruled out. The public interface simplifies the training schedule and checkpoint selection. Private images, individual records and model weights are excluded. This research code has no clinical validation.
