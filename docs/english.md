# Training on your own studies

[Overview](../README.md) · [操作说明](usage.md) · [Public experiment](reproduction.md)

Use authorized, de-identified 8-bit grayscale or RGB images. Each line in a JSONL manifest represents one examination. Paths are relative to the manifest directory. This example illustrates the schema.

```json
{"study_id":"s-01","patient_id":"p-01","images":["a.png","b.png"],"labels":[0,0,0,0,0,0,1,0,1,0]}
```

Label order is enlarged cardiomediastinum, pneumothorax, consolidation, pneumonia, edema, cardiomegaly, atelectasis, lung opacity, pleural effusion and no finding. In the original cohort, zero means the label was unlisted. Resolve uncertainty explicitly before training. For inference, omit `labels`. DICOM processing is outside this interface.

Partition by patient. Every validation label requires both positive and negative cases. The loader checks for overlapping IDs and resolved paths. It cannot detect a copied image with a new path. Images are padded to a square and normalized. Training adds random cropping and horizontal flips, which require review for laterality-sensitive labels.

## Compare two training runs

From the repository root with CUDA-enabled PyTorch, run the following commands in separate output directories. The optional `--pretrained` flag retrieves timm's default weights. Alternatively supply a compatible local `--encoder path.safetensors` containing `backbone.*` and optional `bn.*` keys. Neither is a release of the original research checkpoint.

```bash
python -m src.pipeline train --train data/train.jsonl --valid data/dev.jsonl --arch convnextv2_base --pretrained --device cuda --single-probability 0 --out runs/full
python -m src.pipeline train --train data/train.jsonl --valid data/dev.jsonl --arch convnextv2_base --pretrained --device cuda --single-probability 0.5 --out runs/thin
python -m src.pipeline predict --checkpoint runs/thin/best.safetensors --manifest data/holdout.jsonl --device cuda --out runs/thin/holdout.csv
```

`--batch-size` counts studies. `--image-batch` limits images in each encoder call. Reduce the study batch first if memory is limited. Validation retains all images. Checkpoint selection uses overall development AUROC. This public version omits the historical four-image cap and uses a simplified optimizer schedule.

## Evaluate and audit

The following example checks the development results. Use a separate patient-disjoint holdout for inference about generalization.

```bash
python -m src.compare --targets runs/full/targets.csv --metadata runs/full/metadata.csv --reference runs/full/predictions.csv --candidate runs/thin/predictions.csv
```

For five-arm analysis, put `targets.csv`, `metadata.csv` and `control.csv`, `single50.csv`, `ap50.csv`, `independent50.csv` and `distill.csv` in one private directory. Run `python -m experiments.subgroups path/to/directory`. Each prediction matrix and target matrix has exactly `Study_id` and `class_1` through `class_10`. Metadata requires `Study_id`, `Subject_id` and `n_images`. Keep patient-level outputs private. The built-in trainer implements the control and random-single intervention. The other three arms require externally prepared predictions.
