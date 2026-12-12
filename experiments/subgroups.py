"""Audit matched predictions and estimate the difference between subgroup gains.

Input directory: metadata.csv, targets.csv and one prediction matrix per method.
The output contains aggregate statistics only. Input cohorts remain local.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compare import compare, weighted_auc
from src.study_metrics import CLASS_COLUMNS, evaluate_studies

METHODS = ("control", "single50", "ap50", "independent50", "distill")
COLUMNS = list(CLASS_COLUMNS)


def difference_in_gains(y, base, new, patient, multi, reps=2000, seed=20261020):
    """Resample the whole cohort so each patient's two subgroup weights agree."""
    groups, index = np.unique(patient, return_inverse=True)
    rng = np.random.default_rng(seed)
    prepared = []
    for mask in (~multi, multi):
        labels = y[mask]
        bins = [
            [np.unique(col, return_inverse=True)[1] for col in pred[mask].T] for pred in (base, new)
        ]
        prepared.append((labels, bins, index[mask]))

    def statistic(counts):
        gains = []
        for labels, bins, ids in prepared:
            w = counts[ids]
            pos = w @ labels
            if np.any((pos == 0) | (pos == w.sum())):
                return np.nan
            estimates = [
                np.mean(
                    [
                        weighted_auc(label, rank, w)
                        for label, rank in zip(labels.T, model, strict=True)
                    ]
                )
                for model in bins
            ]
            gains.append(estimates[1] - estimates[0])
        return gains[1] - gains[0]

    values = []
    for _ in range(reps):
        draw = rng.integers(len(groups), size=len(groups))
        values.append(statistic(np.bincount(draw, minlength=len(groups))))
    valid = np.asarray(values)[np.isfinite(values)]
    return {
        "delta_multi_minus_single": statistic(np.ones(len(groups), dtype=int)),
        "both_groups": len(set(patient[multi]) & set(patient[~multi])),
        "seed": seed,
        "draws": reps,
        "valid_draws": len(valid),
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
    }


def audit(root, reps=2000):
    def read(name):
        return pd.read_csv(
            root / (name + ".csv"),
            keep_default_na=False,
            dtype={"Study_id": str, "Subject_id": str},
        ).sort_values("Study_id")

    meta, truth = read("metadata"), read("targets")
    predictions = {name: read(name) for name in METHODS}
    control, single = predictions["control"], predictions["single50"]
    primary = compare(truth, control, single, meta, reps)
    multi = meta.n_images.to_numpy() > 1
    arrays = [f[COLUMNS].to_numpy(float) for f in (truth, control, single)]
    interaction = difference_in_gains(*arrays, meta.Subject_id.to_numpy(), multi, reps)
    np.testing.assert_allclose(
        interaction["delta_multi_minus_single"],
        primary["multi"]["delta"] - primary["single"]["delta"],
        atol=1e-12,
    )
    results = {}
    for name, frame in predictions.items():
        overall = evaluate_studies(truth, frame)
        entry = {"overall": overall["macro_auc"], "per_label": overall["per_class_auc"]}
        for key, mask in (("single", ~multi), ("multi", multi)):
            entry[key] = evaluate_studies(truth.iloc[mask], frame.iloc[mask])["macro_auc"]
        results[name] = entry
    return {
        "primary": primary,
        "joint_contrast": interaction,
        "positive_counts": overall["positive_count"],
        "methods": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    opts = p.parse_args()
    print(json.dumps(audit(opts.directory), indent=2, allow_nan=False))
