# Research record

[Overview](../README.md) · [Technical report](../output/pdf/cxr-study-report.pdf) · [Analysis code](../experiments/subgroups.py)

## What changed when training saw fewer images?

The two primary arms share CXR-LT initialization, a ConvNeXt V2-B encoder, 512 px input, an asymmetric loss variant, four epochs and seed 20261017. The internal split contains 14,798 fit studies and 3,715 development studies with disjoint patient sets. A weighted average of single-image and multi-image development AUROC (0.548 and 0.452) selected the epoch. The validation endpoint below is standard macro AUROC, computed over all ten labels.

| Training rule | All 859 | Single 391 | Multiple 468 |
| --- | ---: | ---: | ---: |
| Retain the input | 0.82959 | 0.77404 | 0.85890 |
| Randomly keep one image on half the draws | 0.83398 | 0.77219 | 0.87155 |
| Prefer AP images on half the draws | 0.83119 | 0.77281 | 0.86497 |
| Independently drop each image with probability 0.5 | 0.83193 | 0.77178 | 0.86423 |
| Use full-study predictions as one-image soft targets | 0.83175 | 0.77360 | 0.86381 |

At least one image is always retained. These values were recomputed from matching saved predictions. [Full precision by class](subgroups.json)

**Paired uncertainty.** For each subgroup, patients are drawn with replacement. All of a patient's studies in that subgroup receive the same weight in both model evaluations. The joint contrast resamples the whole cohort before splitting, preserving dependence for the 64 patients in both groups. All 2,000 draws at seed 20261020 were valid for each interval. Relative to the initial analysis, the private archive uses recoded identifiers. This changes finite bootstrap draws slightly while leaving all point estimates intact.

| Difference in macro AUROC | Estimate | 95% percentile interval |
| --- | ---: | ---: |
| Overall | +0.00439 | [−0.00315, +0.01230] |
| Single | −0.00186 | [−0.01213, +0.00683] |
| Multiple | +0.01265 | [+0.00413, +0.02421] |
| Multiple gain minus single gain | +0.01450 | [+0.00302, +0.02992] |

These are post hoc comparisons with no multiplicity correction. A natural single-image study differs from a paired study in more than image count. An informative follow-up would compare a fixed frontal image with and without its paired lateral image in the same examination, then repeat training with several seeds.

## Which other choices mattered?

The following [archived summaries](context.json) come from separate experiments. They do not form a cumulative sequence of improvements.

| Question | Compared results | Interpretation |
| --- | --- | --- |
| Does the frozen encoder transfer? | ImageNet 0.71143, CXR-LT 0.81825 | A large gap on the same backbone. Data sources and objectives both differ. Pretraining overlap is unresolved. |
| Does the loss matter? | BCE 0.82422, asymmetric 0.82833 | The loss ranking also held on [ChestMNIST](reproduction.md) under a different protocol. |
| Can the image features be reused? | End-to-end asymmetric 0.82833, set attention on frozen features 0.83422 | The readout merits separate testing. |
| How should views be pooled? | Mean logits 0.83381, mean probabilities 0.83319, maximum 0.82949, noisy-OR 0.74587 | Same-checkpoint replay. The mean-logit replay differed by 0.00017 from the archived primary score. |
| Are fitted ensemble weights helpful? | Equal 0.83660, greedy 0.82754 | Twelve models, 25 selection steps and five patient-grouped folds. Only weight fitting was cross-validated. |

## Deployment measurements

Separate ONNX W8A16 runs, TensorRT 10.9 on a Tesla T4 with two CPU cores. Five warm-ups followed by 100 timed studies per configuration. Each row had zero reported failures. Engine construction was excluded.

| Model | File size (MiB) | Inference and pooling (ms) | End to end (ms) |
| --- | ---: | ---: | ---: |
| CAFormer-S36 384 | 36.25 | 22.523 | 71.190 |
| CAFormer-S36 512 | 36.55 | 24.765 | 79.495 |
| ConvNeXt V2-B 512 | 85.55 | 30.809 | 77.485 |
| DINOv2-B 384 | 85.26 | 23.818 | 81.299 |
| ConvNeXt-B + ConvNeXt V2-B + DINOv2-B | 256.32 | 64.199 | 116.880 |

The ensemble missed the 100 ms end-to-end target even though its inference and pooling mean was below it. These figures are means from a separate deployment stack, without tail latency estimates.
