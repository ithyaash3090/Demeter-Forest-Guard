"""Regression checks for the validation-only checkpoint replay command."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from ml.siamese_unet import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    from scripts.replay_training import check_history


@unittest.skipUnless(TORCH_AVAILABLE, "training requires PyTorch")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        report = (
            Path(__file__).resolve().parents[1] / "ml" / "rare_change_validation.json"
        )
        self.record = json.loads(report.read_text(encoding="utf-8"))
        # Repeat the published winning epoch to exercise exact ties on a full log.
        winner = self.record["history"][self.record["best_epoch"] - 1]
        rows = [
            deepcopy(dict(winner, epoch=i, groups=self.record["selected_groups"]))
            for i in (1, 2)
        ]
        self.record = {
            "history": rows,
            "best_epoch": 1,
            "recipe": {"epochs": 2, "seed": 42},
        }
        self.checkpoint = {
            **self.record["recipe"],
            "best_epoch": 1,
            "raw_threshold": 0.411,
        }

    def test_complete_validation_history(self):
        best = check_history(self.record, self.checkpoint)
        self.assertEqual(best["epoch"], 1)
        self.assertEqual(len(best["groups"]), 5)
        self.assertEqual(
            sum(best["pooled"][k] for k in ("tp", "tn", "fp", "fn")), 49 * 480 * 480
        )
        self.assertEqual(best["pooled"]["f1"], 0.559853)

    def test_mismatched_checkpoint(self):
        for key, value in (("seed", 17), ("best_epoch", 2), ("raw_threshold", 0.410)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_history(self.record, {**self.checkpoint, key: value})

    def test_partial_or_inconsistent_run(self):
        rows = self.record["history"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            check_history({**self.record, "history": rows[:-1]}, self.checkpoint)
        rows[-1]["pooled"]["tp"] += 1
        with self.assertRaisesRegex(ValueError, "counts"):
            check_history(self.record, self.checkpoint)

    def test_population_drift(self):
        groups = self.record["history"][1]["groups"]
        groups["other"] = groups.pop(next(iter(groups)))
        with self.assertRaisesRegex(ValueError, "population"):
            check_history(self.record, self.checkpoint)

    def test_off_grid_threshold(self):
        self.record["history"][0]["threshold"] = 0.5555
        with self.assertRaisesRegex(ValueError, "Off-grid"):
            check_history(self.record, self.checkpoint)
