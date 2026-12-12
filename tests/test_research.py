"""Consistency checks for the report, plus a known paired interaction."""

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.chestmnist import LABELS, SEEDS, model
from experiments.subgroups import difference_in_gains

DOCS = Path(__file__).resolve().parents[1] / "docs"


class ResearchTests(unittest.TestCase):
    def test_same_patient_draws_cancel(self):
        # The two strata have identical outcomes and paired scores for each patient.
        # Their bootstrap differences cancel exactly, even under sampling noise.
        ids = np.tile(np.arange(12), 2)
        y = (ids % 2)[:, None]
        a, b = (ids % 5)[:, None], (ids % 3)[:, None]
        result = difference_in_gains(y, a, b, ids, np.arange(24) >= 12, reps=100)
        self.assertEqual(result["both_groups"], 12)
        self.assertGreater(result["valid_draws"], 90)
        self.assertEqual(result["ci95"], [0.0, 0.0])

    def test_known_interaction_sign(self):
        y = (np.arange(20) % 2)[:, None]
        base = np.zeros_like(y)
        multi = np.arange(20) >= 10
        new = np.where(multi[:, None], y, 1 - y)
        result = difference_in_gains(y, base, new, np.arange(20), multi, reps=30)
        self.assertEqual(result["delta_multi_minus_single"], 1)
        self.assertEqual(result["ci95"], [1, 1])

    def test_published_cohort(self):
        s = json.loads((DOCS / "subgroups.json").read_bytes())
        primary = s["primary"]
        self.assertEqual(primary, json.loads((DOCS / "ablation.json").read_bytes()))
        for entry in s["methods"].values():
            self.assertAlmostEqual(entry["overall"], np.mean(list(entry["per_label"].values())))
        self.assertAlmostEqual(
            s["joint_contrast"]["delta_multi_minus_single"],
            primary["multi"]["delta"] - primary["single"]["delta"],
        )
        self.assertEqual(
            primary["multi"]["patients"]
            + primary["single"]["patients"]
            - s["joint_contrast"]["both_groups"],
            primary["overall"]["patients"],
        )

    def test_public_benchmark(self):
        doc = json.loads((DOCS / "chestmnist.json").read_bytes())
        self.assertEqual(doc["labels"], LABELS)
        self.assertEqual(model()(torch.zeros(2, 1, 28, 28)).shape, (2, 14))
        self.assertEqual(len(doc["runs"]), 6)
        for seed in SEEDS:
            pair = [r for r in doc["runs"] if r["seed"] == seed]
            self.assertEqual({r["loss"] for r in pair}, {"bce", "asl"})
            for run in pair:
                self.assertEqual(run["selected_epoch"], np.argmax(run["validation"]) + 1)
                for metric in ["auc", "ap"]:
                    self.assertEqual(len(run["test"][metric]), 14)
                    self.assertAlmostEqual(
                        run["test"]["macro_" + metric], np.mean(run["test"][metric])
                    )
