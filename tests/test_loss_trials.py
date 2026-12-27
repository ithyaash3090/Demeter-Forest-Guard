"""Validation safeguards for the optional PyTorch loss experiment."""

import json
import unittest
from pathlib import Path

from ml import siamese_unet as net

if net.TORCH_AVAILABLE:
    import numpy as np
    import torch

    from ml import loss_trials as trials


@unittest.skipUnless(net.TORCH_AVAILABLE, "requires PyTorch")
class LossTrialsTest(unittest.TestCase):
    def test_empty_and_all_positive_gradients(self):
        for target in (0.0, 1.0):
            for loss in (
                net.BCEDiceLoss(),
                net.BCEDiceLoss(pos_weight=2.0),
                net.BCEDiceLoss(pos_weight=4.0),
                trials.HardNegativeLoss(),
            ):
                with self.subTest(target=target, loss=loss):
                    logits = torch.zeros((2, 1, 8, 8), requires_grad=True)
                    value = loss(logits, torch.full_like(logits, target))
                    value.backward()
                    self.assertTrue(torch.isfinite(value))
                    self.assertTrue(torch.isfinite(logits.grad).all())
                    self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_mining_keeps_hardest_and_seeded_sample(self):
        scores = torch.arange(204, dtype=torch.float32)
        targets = torch.zeros_like(scores)
        targets[0] = 1

        def sample():
            return trials.mining_mask(
                scores, targets, torch.Generator().manual_seed(42)
            )

        first = sample()
        self.assertTrue(torch.equal(first, sample()))
        self.assertTrue(first[0] and first[-3:].all())
        self.assertEqual(first.sum().item(), 6)

    def test_eval_disables_mining(self):
        logits = torch.linspace(-3, 3, 200).reshape(2, 1, 10, 10)
        labels = torch.zeros_like(logits)
        self.assertEqual(
            trials.HardNegativeLoss().eval()(logits, labels),
            net.BCEDiceLoss()(logits, labels),
        )

    def test_boundary_ties_and_shared_group_threshold(self):
        scores = np.zeros((2, 126))
        labels = np.zeros_like(scores)
        labels[:, 0] = 1
        scores[:, 0] = [0.9, 0.5]
        scores[0, 1:3] = 0.8
        scores[1, 1:3] = 0.6
        result = trials.summarize(scores, labels, ["A", "B"])
        self.assertEqual(result["pooled"]["fp"], 2)
        self.assertEqual(result["pooled"]["fp_per_pair"], 1)
        self.assertEqual(result["pooled"]["recall"], 0.5)
        self.assertEqual(result["groups"]["B"]["tp"], 0)
        self.assertEqual(result["groups"]["A"]["fp"], 2)
        self.assertLessEqual(result["pooled"]["false_positive_rate"], 0.012)

    def test_retain_baseline_unless_both_targets_met(self):
        def arm(tp, fp):
            return {
                "pooled": net.metrics_from_counts(
                    tp, fp, 10000 - fp, 100 - tp
                ).model_dump()
            }

        rows = {
            "baseline": arm(50, 0),
            "small_gain": arm(53, 0),
            "lower_f1": arm(60, 100),
        }
        self.assertEqual(trials.select_loss(rows), "baseline")
        rows["pass"] = arm(54, 0)
        self.assertEqual(trials.select_loss(rows), "pass")

        rows["over_budget"] = arm(100, 121)
        with self.assertRaisesRegex(ValueError, "FPR ceiling"):
            trials.select_loss(rows)

    def test_wrong_archive_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            trials.load_inputs(Path(__file__))


class RecordedComparisonTest(unittest.TestCase):
    def test_validation_report(self):
        folder = Path(__file__).resolve().parents[1] / "ml"
        report = json.loads((folder / "loss_comparison.json").read_text())
        release = json.loads((folder / "forest_change_v1.json").read_text())
        for key in ("archive_sha256", "dataset_revision", "split_counts"):
            self.assertEqual(report[key], release[key])
        self.assertEqual(report["evaluation_split"], "val")
        self.assertFalse(report["confidence_available"])
        results = report["results"]
        self.assertEqual(
            set(results), {"baseline", "positive_2", "positive_4", "hard_negative"}
        )
        reference = results["baseline"]["groups"]
        for row in results.values():
            pooled = row["pooled"]
            self.assertEqual(pooled["pairs"], 49)
            self.assertLessEqual(
                pooled["fp"] * 1000, 12 * (pooled["fp"] + pooled["tn"])
            )
            self.assertEqual(set(row["groups"]), set(reference))
            for key in ("tp", "fp", "tn", "fn", "pairs"):
                self.assertEqual(
                    sum(group[key] for group in row["groups"].values()), pooled[key]
                )
            for name, group in row["groups"].items():
                expected = reference[name]
                self.assertEqual(
                    group["tp"] + group["fn"], expected["tp"] + expected["fn"]
                )
                self.assertEqual(
                    group["tn"] + group["fp"], expected["tn"] + expected["fp"]
                )
