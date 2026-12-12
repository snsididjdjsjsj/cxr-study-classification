"""Synthetic metric contracts. Never loads competition data or trains a model."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.study_metrics import CLASS_COLUMNS, evaluate_studies


class StudyMetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261016)
        self.y = rng.integers(0, 2, (30, 10))
        self.p = rng.uniform(0, 1, (30, 10))
        self.targets = self.frame(self.y)
        self.predictions = self.frame(self.p)

    @staticmethod
    def frame(values):
        frame = pd.DataFrame(values, columns=CLASS_COLUMNS)
        frame.insert(0, "Study_id", [f"study_{i:05}" for i in range(len(values))])
        return frame

    def test_reference_macro_and_row_alignment(self):
        actual = evaluate_studies(self.targets, self.predictions.iloc[::-1])
        self.assertAlmostEqual(
            actual["macro_auc"], roc_auc_score(self.y, self.p, average="macro"), places=14
        )
        self.assertEqual(actual["n_studies"], 30)

    def test_perfect_reverse_and_tied_scores(self):
        self.assertEqual(evaluate_studies(self.targets, self.frame(self.y))["macro_auc"], 1.0)
        self.assertEqual(evaluate_studies(self.targets, self.frame(1 - self.y))["macro_auc"], 0.0)
        self.assertEqual(
            evaluate_studies(self.targets, self.frame(np.full((30, 10), 0.5)))["macro_auc"], 0.5
        )

    def test_f1_threshold_does_not_change_auc(self):
        a = evaluate_studies(self.targets, self.predictions, f1_threshold=0.2)
        b = evaluate_studies(self.targets, self.predictions, f1_threshold=0.8)
        self.assertEqual(a["macro_auc"], b["macro_auc"])
        self.assertNotEqual(a["macro_f1"], b["macro_f1"])

    def test_macro_is_unweighted_mean(self):
        p = self.y.astype(float)
        p[:, 0] = 1 - p[:, 0]
        result = evaluate_studies(self.targets, self.frame(p))
        self.assertAlmostEqual(result["macro_auc"], 0.9)

    def test_no_missing_studies_or_duplicate_image_rows(self):
        with self.assertRaises(ValueError):
            evaluate_studies(self.targets, self.predictions.iloc[:-1])
        with self.assertRaises(ValueError):
            evaluate_studies(self.targets, pd.concat([self.predictions, self.predictions.iloc[:1]]))
        wrong = self.predictions.copy()
        wrong.loc[0, "Study_id"] = "unknown"
        with self.assertRaises(ValueError):
            evaluate_studies(self.targets, wrong)

    def test_unknown_targets_and_omitted_class_are_rejected(self):
        for value in [np.nan, -1, 0.5]:
            target = self.frame(self.y.astype(float))
            target.loc[0, "class_1"] = value
            with self.assertRaises(ValueError):
                evaluate_studies(target, self.predictions)
        with self.assertRaises(ValueError):
            evaluate_studies(self.targets, self.predictions.drop(columns=["class_10"]))

    def test_invalid_probabilities(self):
        for value in [np.nan, np.inf, -0.1, 1.1]:
            prediction = self.predictions.copy()
            prediction.loc[0, "class_1"] = value
            with self.assertRaises(ValueError):
                evaluate_studies(self.targets, prediction)

    def test_degenerate_classes_are_not_silently_skipped(self):
        target = self.targets.copy()
        target["class_10"] = 0
        with self.assertRaisesRegex(ValueError, "Undefined AUROC"):
            evaluate_studies(target, self.predictions)

    def test_class_column_names_define_order(self):
        columns = ["Study_id", *reversed(CLASS_COLUMNS)]
        a = evaluate_studies(self.targets, self.predictions)
        b = evaluate_studies(self.targets.loc[:, columns], self.predictions.loc[:, columns])
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
