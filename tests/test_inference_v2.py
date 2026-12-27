"""Small offline checks. The default non-ML CI installation need not include torch."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ml.siamese_unet import TORCH_AVAILABLE, TORCHVISION_AVAILABLE
from ml.validation_grid import GRID, counts, histogram, select

if TORCH_AVAILABLE and TORCHVISION_AVAILABLE:
    import torch

    from ml import benchmark_v2, postprocess
    from ml.compare_change_maps import (
        compute_siamese_change_map,
    )
    from ml.siamese_v2 import (
        transform,
    )


class ValidationGridTests(unittest.TestCase):
    def test_exact_threshold_edges_and_average_precision(self):
        scores = np.array([0, 0.5, 0.501, 1, 0.12, 0.50099], np.float32)
        truth = np.array([0, 0, 1, 1, 0, 0], bool)
        hist = histogram(scores, truth)
        for index, threshold in enumerate(GRID):
            pred = scores >= threshold
            row = counts(hist, index)
            self.assertEqual(row["tp"], (pred & truth).sum())
            self.assertEqual(row["fp"], (pred & ~truth).sum())
        result = select({"one": hist}, split="val")
        self.assertEqual(result["threshold"], 0.501)
        self.assertEqual(result["grid_average_precision"], 1.0)
        self.assertEqual(result["pooled"]["f1"], 1.0)

    def test_no_test_tuning_no_infinite_scores(self):
        with self.assertRaises(ValueError):
            select({"one": histogram([1], [1])}, split="test")
        for x, y in [
            ([np.nan], [1]),
            ([np.inf], [0]),
            ([-1], [0]),
            ([0], [2]),
            ([], []),
        ]:
            with self.assertRaises(ValueError):
                histogram(x, y)
        empty = select({"empty": histogram([0.2, 0.4], [0, 0])}, split="val")
        self.assertEqual(empty["threshold"], 1.0)
        self.assertEqual(empty["grid_average_precision"], 0.0)


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE, "optional ML dependencies"
)
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(4)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)

    def test_all_orientations_and_exact_inverse(self):
        a = torch.arange(15).reshape(1, 1, 3, 5)
        self.assertEqual(
            len({tuple(transform(a, k).flatten().tolist()) for k in range(8)}), 8
        )
        for view in range(8):
            self.assertTrue(
                torch.equal(a, transform(transform(a, view), view, inverse=True))
            )
        net = SimpleNamespace(predict_raw_score_map=lambda a, b: a + b)
        for score in postprocess.view_scores(net, a, a).values():
            self.assertTrue(torch.equal(score, 2 * a))

    def test_bad_digest_stops_before_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.zip"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "pinned"):
                benchmark_v2.evaluation_data(path, "val")
            with patch.object(
                benchmark_v2, "evaluation_data", side_effect=AssertionError
            ):
                benchmark_v2.write_new(Path(tmp) / "lock.json", {})
                with self.assertRaisesRegex(ValueError, "digest"):
                    benchmark_v2.evaluate(path, path, path, Path(tmp), "bad")


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE, "optional ML dependencies"
)
class InferenceTests(unittest.TestCase):
    def test_raw_view_provenance_and_default_identity(self):
        class Net(torch.nn.Module):
            model_version = "fixture"

            def predict_raw_score_map(self, a, b):
                return (a - b).abs().mean(dim=1, keepdim=True)

        before = [[(0, 0, 0), (200, 100, 50)]]
        after = [[(255, 255, 255), (120, 80, 60)]]
        a = compute_siamese_change_map(before, after, model=Net(), device="cpu")
        b = compute_siamese_change_map(
            before, after, model=Net(), device="cpu", tta_views=8
        )
        self.assertEqual(a.score_map, b.score_map)
        self.assertEqual(a.provenance.model_version, "fixture")
        self.assertEqual(b.provenance.model_version, "fixture-tta8")
        self.assertFalse(b.confidence_available)
        with self.assertRaises(ValueError):
            postprocess.view_scores(Net(), None, None, (3,))

    def test_macro_and_pooled_rank_and_failed_fits(self):
        y = np.zeros((2, 12, 12), dtype=bool)
        y[:, :, :6] = True
        wrong = np.where(y, 0.1, 0.9).astype(np.float32)
        right = 1 - wrong
        with patch.object(postprocess, "_fit_curve", side_effect=ValueError):
            best, _, cal = postprocess.select_policy(
                {1: wrong, 2: right}, y, ["A", "B"], split="val"
            )
        self.assertEqual(best["policy"]["views"], 2)
        self.assertEqual(cal["method"], "raw")
        self.assertIsNone(cal["curve"])

    def test_hash_guard_rejects_a_different_checkpoint_before_scoring(self):
        from ml.provenance import compute_file_sha256
        from ml.release import load_release

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = load_release()
            checkpoint = root / "candidate.pt"
            checkpoint.write_bytes(b"changed")
            lock = {
                "release": "forest-change-v2",
                "archive_sha256": release.archive_sha256,
                "split_counts": release.split_counts,
                "linked_groups": release.linked_groups,
                "threshold_selected_on": "validation_only",
                "selected_run": 0,
                "runs": [{"checkpoint_sha256": "0" * 64}],
            }
            benchmark_v2.write_new(root / "lock.json", lock)
            digest = compute_file_sha256(root / "lock.json")
            with self.assertRaisesRegex(ValueError, "Checkpoint differs"):
                benchmark_v2.verify_lock(root, checkpoint, digest)
            with self.assertRaises(FileExistsError):
                benchmark_v2.write_new(root / "lock.json", lock)

    def test_hysteresis_area_and_isolation(self):
        x = np.array([[0.9, 0.45, 0.44, 0.2, 0.46], [0, 0, 0, 0, 0.9]], np.float32)
        mask = postprocess.components(x, 0.5, 0.8, 3)
        np.testing.assert_array_equal(mask, [[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]])
        stack = np.stack([x, np.zeros_like(x)])
        self.assertEqual(postprocess.smooth(stack, 5)[1].sum(), 0)
        with self.assertRaises(ValueError):
            postprocess.components(stack, 0.5, 0.8, 1)

    def test_select_and_reapply_policy_without_refitting(self):
        y = np.zeros((3, 12, 12), bool)
        y[:, :6, :6] = True
        scores = np.where(y, 0.9, 0.1).astype(np.float32)
        for split in ("train", "test"):
            with self.assertRaises(ValueError):
                postprocess.select_policy({1: scores}, y, list("abc"), split=split)
            with self.assertRaises(ValueError):
                postprocess.compare_calibration({}, split=split)
        best, trials, cal = postprocess.select_policy(
            {1: scores}, y, list("abc"), split="val"
        )
        self.assertEqual(len(trials), 7)
        self.assertEqual(best["pooled"]["f1"], 1)
        for pair, label in zip(scores, y):
            np.testing.assert_array_equal(
                postprocess.decide(pair, best["policy"]), label
            )
        self.assertEqual(
            set(cal["group_oof_brier"]), {"raw", "platt", "temperature", "isotonic"}
        )
        self.assertTrue(np.all(np.diff(cal["curve"]) >= 0))
        self.assertLess(
            cal["group_oof_brier"][cal["method"]], cal["group_oof_brier"]["raw"]
        )

    def test_one_class_fold_fails_closed(self):
        groups = {"a": histogram([0, 0.3], [0, 0]), "b": histogram([0.6, 0.7], [1, 1])}
        cal = postprocess.compare_calibration(groups, split="val")
        self.assertEqual(cal["method"], "raw")
        self.assertIsNone(postprocess.calibrated_scores(np.array([0.2]), cal))
