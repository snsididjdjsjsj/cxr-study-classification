"""Offline regression tests using only generated examples."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.compare import compare, weighted_auc
from src.data import StudyBags, check_disjoint, collate, read_manifest
from src.demo import generate, run
from src.model import StudyModel, asymmetric_loss, mean_logits


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_contract_hash(self):
        root = Path(__file__).resolve().parents[1]
        contract = json.loads((root / "contracts/evaluation_v1.json").read_text())
        digest = hashlib.sha256((root / "src/study_metrics.py").read_bytes()).hexdigest()
        self.assertEqual(digest, contract["source_sha256"])

    def test_split_and_view_sampling(self):
        data = read_manifest(Path(generate(self.root, "train", 4)))
        with self.assertRaisesRegex(ValueError, "patient_id"):
            check_disjoint(data[:1], data[1:])
        check_disjoint(data[:2], data[2:])
        for train, expected in [(True, [1, 1]), (False, [1, 2])]:
            ds = StudyBags(data, 64, train=train, single_probability=1)
            _, _, counts, _ = collate([ds[0], ds[1]])
            self.assertEqual(counts.tolist(), expected)

    def test_invalid_manifest(self):
        path = Path(generate(self.root, "train", 2))
        row = json.loads(path.read_text().splitlines()[0])
        for change in (
            {"images": []},
            {"images": row["images"] * 2},
            {"labels": [0] * 9},
            {"images": ["../outside.png"]},
            {"patient_id": ""},
        ):
            path.write_text(json.dumps(row | change))
            with self.assertRaises(ValueError):
                read_manifest(path)
        del row["labels"]
        path.write_text(json.dumps(row))
        self.assertIsNone(read_manifest(path, labeled=False)[0].labels)

    def test_equal_study_weight_and_gradients(self):
        x = torch.tensor([[1.0], [3.0], [9.0]], requires_grad=True)
        scores = mean_logits(x, torch.tensor([0, 0, 1]), torch.tensor([2, 1]))
        torch.testing.assert_close(scores, torch.tensor([[2.0], [9.0]]))
        scores.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[0.5], [0.5], [1.0]]))

    def test_order_and_chunk_invariance_at_inference(self):
        model = StudyModel().eval()
        images = torch.rand(3, 3, 64, 64)
        index, counts = torch.tensor([0, 1, 1]), torch.tensor([1, 2])
        a = model(images, index, counts, 3)
        b = model(images.flip(0), index.flip(0), counts, 1)
        torch.testing.assert_close(a, b)

    def test_extreme_logits(self):
        x = torch.tensor([[200.0, -200.0]], requires_grad=True)
        loss = asymmetric_loss(x, torch.zeros_like(x))
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(x.grad).all())

    def test_bootstrap_ties_and_patient_multiplicities(self):
        y = np.array([1, 0, 1, 0, 1])
        bins = np.array([0, 0, 1, 2, 2])
        w = np.array([2, 2, 1, 0, 3])
        expected = roc_auc_score(np.repeat(y, w), np.repeat(bins, w))
        self.assertAlmostEqual(weighted_auc(y, bins, w), expected)

    def test_end_to_end_replay_and_comparison(self):
        out = self.root / "run"
        run(out)
        truth, pred, meta = [
            pd.read_csv(out / "model" / f"{name}.csv")
            for name in ("targets", "predictions", "metadata")
        ]
        report = compare(truth, pred, pred.iloc[::-1], meta, reps=30)
        self.assertEqual(report["overall"]["patients"], 8)
        self.assertEqual(report["multi"]["ci95"], [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "Metadata"):
            compare(truth, pred, pred, meta.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "sets differ"):
            compare(truth, pred, pred.iloc[1:], meta)
