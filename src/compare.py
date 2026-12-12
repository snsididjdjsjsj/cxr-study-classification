"""Paired, patient-clustered AUROC contrasts on matched studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .study_metrics import CLASS_COLUMNS, evaluate_studies


def weighted_auc(y, bins, weights):
    """AUC for one resample from ascending integer score bins. Tied positive-negative pairs receive half credit.

    Weights are integer study multiplicities. Sorting scores once lets us
    evaluate many bootstrap samples without materializing duplicate rows.
    """
    pos = np.bincount(bins, weights=weights * y)
    neg = np.bincount(bins, weights=weights * (1 - y))
    pairs = pos.sum() * neg.sum()
    if pairs == 0:
        return np.nan
    return pos @ (neg.cumsum() - 0.5 * neg) / pairs


def paired_interval(y, reference, candidate, patients, reps, seed):
    """Resample patients with replacement, retaining all their studies together."""
    if reps < 1:
        raise ValueError("reps must be positive")
    unique, patient_index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    # Precompute score bins for the two models and every label.
    bins = [
        [np.unique(column, return_inverse=True)[1] for column in p.T]
        for p in (reference, candidate)
    ]
    deltas = []
    for _ in range(reps):
        draw = rng.integers(len(unique), size=len(unique))
        weights = np.bincount(draw, minlength=len(unique))[patient_index]
        positives = weights @ y
        if np.any((positives == 0) | (positives == weights.sum())):
            continue  # The ten-class estimand is undefined for this entire draw.
        aucs = [
            np.mean(
                [
                    weighted_auc(label, ranks, weights)
                    for label, ranks in zip(y.T, model_bins, strict=True)
                ]
            )
            for model_bins in bins
        ]
        deltas.append(aucs[1] - aucs[0])
    return {
        "patients": len(unique),
        "draws": reps,
        "valid_draws": len(deltas),
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None,
    }


def compare(targets, reference, candidate, metadata, reps=2000, seed=20261020):
    """Require identical coverage. Never improve a score by dropping unmatched IDs."""
    for frame in (reference, candidate):
        evaluate_studies(targets, frame)
    meta = metadata.set_index("Study_id")
    if not meta.index.is_unique or set(meta.index) != set(targets.Study_id):
        raise ValueError("Metadata does not match the study IDs")
    meta = meta.sort_index()
    n = meta.n_images.to_numpy(dtype=float)
    if not np.isfinite(n).all() or (n < 1).any() or (n % 1 != 0).any():
        raise ValueError("Expected positive integer image counts")
    if (
        meta.Subject_id.isna().any()
        or not meta.Subject_id.map(
            lambda x: isinstance(x, str) and bool(x.strip()) and x == x.strip()
        ).all()
    ):
        raise ValueError("Expected nonempty patient IDs")

    aligned = [
        frame.set_index("Study_id").loc[meta.index, list(CLASS_COLUMNS)].reset_index()
        for frame in (targets, reference, candidate)
    ]
    result = {"seed": seed}
    for name, mask in (("overall", n > 0), ("single", n == 1), ("multi", n > 1)):
        if not mask.any():
            continue
        truth, ref, cand = [frame.loc[mask] for frame in aligned]
        base, new = [evaluate_studies(truth, p)["macro_auc"] for p in (ref, cand)]
        y, r, c = [f[list(CLASS_COLUMNS)].to_numpy(dtype=float) for f in (truth, ref, cand)]
        result[name] = {
            "studies": len(y),
            "reference": base,
            "candidate": new,
            "delta": new - base,
            **paired_interval(y, r, c, meta.Subject_id[mask].to_numpy(), reps, seed),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets", "reference", "candidate", "metadata"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261020)
    args = parser.parse_args()
    frames = [
        pd.read_csv(path, dtype={"Study_id": str, "Subject_id": str}, keep_default_na=False)
        for path in (args.targets, args.reference, args.candidate, args.metadata)
    ]
    print(json.dumps(compare(*frames, args.reps, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
