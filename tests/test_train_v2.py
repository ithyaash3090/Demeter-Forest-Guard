"""Regression tests for the opt-in Forest-Change schedule."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ml.siamese_unet import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import numpy as np
    import torch

    from ml import train_v2 as run
    from ml.validation_grid import GRID, counts, histogram, select


@unittest.skipUnless(TORCH_AVAILABLE, "requires PyTorch")
class RareChangeTests(unittest.TestCase):
    def test_float32_reductions_and_gradients(self):
        for loss in (run.BatchBCEDiceLoss(), run.FocalTverskyLoss()):
            for positives in (0, 1, 131072):
                x = torch.zeros(
                    (2, 1, 256, 256), dtype=torch.float16, requires_grad=True
                )
                y = torch.zeros_like(x)
                y.flatten()[:positives] = 1
                value = loss(x, y)
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.isfinite(value))
                value.backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(((x.grad < 0) == y.bool()).all())
                self.assertTrue((x.grad != 0).all())

    def test_grid_matches_inclusive_brute_force(self):
        scores = np.array([0, 0.001, 0.411, 0.411, 0.99, 1], dtype=np.float32)
        labels = np.array([0, 1, 0, 1, 1, 0], dtype=bool)
        hist = histogram(scores, labels)
        self.assertEqual(len(GRID), 1001)
        for i, t in enumerate(GRID):
            m = counts(hist, i)
            self.assertEqual(m["tp"], int((scores[labels] >= t).sum()))
            self.assertEqual(m["fp"], int((scores[~labels] >= t).sum()))
        for bad in (np.nan, -0.1, 1.1):
            with self.assertRaises(ValueError):
                histogram([bad], [0])

    def test_shared_cutoff_ties_and_step_area(self):
        groups = {"a": histogram([0.8, 0.8], [1, 0]), "b": histogram([0.1], [0])}
        result = select(groups, split="val")
        self.assertEqual(result["threshold"], 0.8)
        self.assertEqual(result["grid_average_precision"], 0.5)
        self.assertEqual(result["groups"]["b"]["fp"], 0)
        empty = select({"b": groups["b"]}, split="val")
        self.assertEqual(empty["threshold"], 1)
        self.assertEqual(empty["grid_average_precision"], 0)
        with self.assertRaises(ValueError):
            select(groups, split="test")

    def test_isolation_before_loading_pixels(self):
        with self.assertRaises(ValueError):
            run.load_data(None, ("test",))
        release = run.load_release()
        manifest = SimpleNamespace(
            counts=(232, 49, 53),
            linked_groups=release.linked_groups,
            splits={
                key: [SimpleNamespace(split=key, group_id="shared")]
                for key in ("train", "val")
            },
        )
        with (
            patch.object(
                run, "compute_file_sha256", return_value=release.archive_sha256
            ),
            patch.object(
                run, "load_group_isolated_forest_change_manifest", return_value=manifest
            ),
            self.assertRaisesRegex(ValueError, "Linked group"),
        ):
            run.load_data(None, ("train", "val"))
        pairs = [SimpleNamespace(split="val", pair_id=i) for i in range(49)]

        class Dataset(list):
            pass

        data = Dataset(pairs)
        data.pairs = data
        data[0].split = "test"
        with self.assertRaises(ValueError):
            run.validate(None, data, "cpu", 4)
        data.pop(0)
        with self.assertRaises(ValueError):
            run.validate(None, data, "cpu", 4)

    def test_warmup_and_decay(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(1, 1)
        model.decoder = torch.nn.Linear(1, 1)
        opt, scheduler = run.optimizer_for(model, 0.001, 2, 3)
        for factor in (0.5, 1, 1, 0.7625, 0.2875, 0.05):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.0002 * factor)
            self.assertAlmostEqual(opt.param_groups[1]["lr"], 0.001 * factor)
            opt.step()
            scheduler.step()

    def test_cpu_checkpoint_keeps_earliest_tie(self):
        class Tiny(torch.nn.Module):
            architecture = "tiny"

            def __init__(self, **kwargs):
                super().__init__()
                self.encoder = torch.nn.Conv2d(1, 1, 1)
                self.decoder = torch.nn.Conv2d(1, 1, 1)

            def forward(self, a, b):
                return self.decoder(self.encoder(a - b))

        x = torch.ones(1, 4, 4)
        metrics = select({"a": histogram([0.7], [1])}, split="val")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "SiameseV2", Tiny),
            patch.object(
                run, "load_data", return_value=([(x, x, x)], [None] * 49)
            ) as load,
            patch.object(run, "validate", return_value=metrics),
        ):
            out = Path(tmp) / "run"
            run.train(None, out, epochs=2, augment=False, device="cpu")
            load.assert_called_once_with(None, ("train", "val"))
            ck = torch.load(out / "selected.pt", weights_only=True)
            Tiny().load_state_dict(ck["state_dict"])
            self.assertFalse(ck["amp"])
            self.assertEqual(ck["best_epoch"], 1)
            self.assertEqual(ck["raw_threshold"], 0.7)
            self.assertEqual(
                len(json.loads((out / "training.json").read_text())["history"]), 2
            )
