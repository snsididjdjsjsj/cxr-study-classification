# Reproduce the public experiment

[Overview](../README.md) · [Implementation](../experiments/chestmnist.py) · [Per-label results](chestmnist.json)

## Two ways to verify the project

| Check | Inputs | What it establishes |
| --- | --- | --- |
| `python -m src.demo` | Generated geometry | Study grouping, training and exact checkpoint replay on CPU |
| `python -m experiments.chestmnist` | Public images | A matched loss comparison using real chest radiographs |

The ten-label historical study has restricted inputs. Its aggregates, statistical code and model design are public. Neither command reconstructs those private predictions.

## Run all six fits

Start with Python 3.12 in an isolated environment, from the repository root.

```bash
python -m pip install -r requirements.txt
python -m experiments.chestmnist
```

The script retrieves the [official ChestMNIST archive](https://zenodo.org/records/10519652/files/chestmnist.npz?download=1) (82,802,576 bytes) and checks the [publisher's MD5](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). For an offline run, supply `--data path/to/chestmnist.npz`. The archive SHA-256 is `12c11b8956805ea3151f0ce7b4e64e634d4f5fce87fe72b7e084ebe5a48d33df`. The file `runs/chestmnist.json` records validation scores, selected epochs, package versions and all test metrics.

The reference used Python 3.12.13, torch 2.15.0+cpu, NumPy 2.5.5 and scikit-learn 1.10.0 on Windows with four CPU threads. Cross-platform numerical differences are possible. The official splits contain 78,468 training, 11,219 validation and 22,433 test images. Each grayscale image is 28 × 28 with 14 binary targets. The network has two convolutional layers and shares the project attention head and asymmetric loss implementation. AdamW uses learning rate 0.003, weight decay 0.01 and batch size 256. Three epochs per run, highest validation macro AUROC selects the checkpoint.

| Seed | BCE AUROC | ASL variant AUROC | BCE macro AP | ASL variant macro AP |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 0.64537 | 0.66645 | 0.08555 | 0.09299 |
| 29 | 0.64836 | 0.65858 | 0.08539 | 0.08806 |
| 43 | 0.64112 | 0.65779 | 0.08480 | 0.08737 |
| Mean | 0.64495 | 0.66094 | 0.08525 | 0.08947 |

AP means average precision. The paired improvement in AUROC ranged from +0.01023 to +0.02108. Three seeds describe variability under this small training budget. ChestMNIST provides individual frontal images, so it cannot test the multi-image hypothesis.

## Rebuild the report

```bash
python -m pip install reportlab==4.5.1
python -m experiments.report
```

This builds the [PDF](../output/pdf/cxr-study-report.pdf) using the committed aggregate records and narrative. It neither downloads data nor retrains a model. To audit the private-input interface with your own prediction matrices, see [study evaluation](english.md#evaluate-and-audit).

Data credit to the MedMNIST team, [Yang et al., Scientific Data (2023)](https://doi.org/10.1038/s41597-022-01721-8). [ChestMNIST](https://zenodo.org/records/10519652) is derived from NIH ChestX-ray14 and distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images are normalized during training. No dataset copies are redistributed here.
