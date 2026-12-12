"""Our own standard multilabel AUROC evaluator; NOT an official competition scorer.

This module deliberately does not convert sparse positive mentions into negatives,
aggregate images, fill missing probabilities, or serialize competition submissions.
Pass an explicitly prepared, complete binary Study_id target matrix only after the
label semantics have been confirmed. One row = one study, class order = 1..10.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

CLASS_COLUMNS = tuple(f"class_{i}" for i in range(1, 11))


def _validate_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not frame.columns.is_unique:
        raise ValueError(f"{name}: duplicate columns")
    expected = {"Study_id", *CLASS_COLUMNS}
    if set(frame.columns) != expected:
        raise ValueError(f"{name}: require exactly Study_id and class_1..class_10")
    ids = frame["Study_id"]
    if ids.isna().any() or not ids.map(lambda x: isinstance(x, str) and bool(x.strip()) and x == x.strip()).all():
        raise ValueError(f"{name}: Study_id must be nonempty exact strings")
    if ids.duplicated().any():
        raise ValueError(f"{name}: duplicate Study_id; image rows must be aggregated explicitly")
    if frame.empty:
        raise ValueError(f"{name}: empty study matrix")
    result = frame.set_index("Study_id").loc[:, list(CLASS_COLUMNS)]
    try:
        values = result.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: all class values must be numeric") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: missing/unknown/nonfinite class values; no implicit filling")
    return pd.DataFrame(values, index=result.index, columns=CLASS_COLUMNS)


def evaluate_studies(targets: pd.DataFrame, predictions: pd.DataFrame, *, f1_threshold: float | None = None) -> dict:
    """Equal-weight mean of 10 per-class ROC AUCs over exactly the same studies.

    A class with only one target value raises instead of being silently omitted.
    Macro-F1 is optional, with an explicit >= threshold and zero_division=0 policy.
    These are local conventions; official exceptional cases remain unverified.
    """
    truth = _validate_frame(targets, "targets")
    scores = _validate_frame(predictions, "predictions")
    if set(truth.index) != set(scores.index):
        raise ValueError("Study_id sets differ; no implicit join/drop/fill")
    scores = scores.loc[truth.index]
    y, p = truth.to_numpy(), scores.to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Targets must be explicitly known binary 0/1; uncertainty requires a confirmed policy")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Predictions must be probabilities in [0,1]")
    degenerate = [i + 1 for i in range(10) if len(np.unique(y[:, i])) != 2]
    if degenerate:
        raise ValueError(f"Undefined AUROC for classes {degenerate}; no silent nanmean/class skipping")
    aucs = [float(roc_auc_score(y[:, i], p[:, i])) for i in range(10)]
    result = {"implementation": "local_standard_multilabel_auroc_not_official",
              "unit": "Study_id", "n_studies": len(y), "class_order": list(range(1, 11)),
              "macro_auc": float(np.mean(aucs)),
              "per_class_auc": {str(i + 1): score for i, score in enumerate(aucs)},
              "positive_count": {str(i + 1): int(y[:, i].sum()) for i in range(10)}}
    if f1_threshold is not None:
        if not np.isfinite(f1_threshold) or not 0 <= f1_threshold <= 1:
            raise ValueError("F1 threshold must be finite and in [0,1]")
        result.update(macro_f1=float(f1_score(y, p >= f1_threshold, average="macro", zero_division=0)),
                      f1_threshold=float(f1_threshold), f1_comparison=">=", f1_zero_division=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, type=Path, help="Confirmed explicit binary Study_id wide matrix")
    parser.add_argument("--predictions", required=True, type=Path, help="Complete probability wide matrix")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--f1-threshold", type=float)
    args = parser.parse_args()
    if args.output.resolve() in {args.targets.resolve(), args.predictions.resolve()}:
        parser.error("Output must not overwrite an input file")
    targets = pd.read_csv(args.targets, dtype={"Study_id": str})
    predictions = pd.read_csv(args.predictions, dtype={"Study_id": str})
    result = evaluate_studies(targets, predictions, f1_threshold=args.f1_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
