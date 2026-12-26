"""P4-T3. Replay simulated evidence without datasets or downloaded weights."""

import json
import unittest

from ml.calibration import (
    ValidationCalibrationReport,
    apply_calibration_grid,
    flatten_score_and_target_grids,
    run_validation_calibration_pipeline,
)
from ml.rgb_diff import compute_rgb_diff
from ml.siamese_unet import (
    TORCH_AVAILABLE,
    TORCHVISION_AVAILABLE,
    SiameseUNetResNet34,
    torch,
)


def validation_snapshot():
    # Repeated intensities exercise ties. The brightest column is obscured.
    levels = [0, 40, 80, 100, 155, 175, 215, 255]
    return json.dumps({
        "before": [[[0, 0, 0] for _ in levels] for _ in range(4)],
        "after": [[[v, v, v] for v in levels] for _ in range(4)],
        "targets": [[v >= 155 for v in levels] for _ in range(4)],
        "valid": [[v != 255 for v in levels] for _ in range(4)],
        "evidence_version": 1,
    })


def replay(snapshot, method, min_samples=20):
    evidence = json.loads(snapshot)
    valid = evidence["valid"]
    raw = compute_rgb_diff(
        evidence["before"], evidence["after"], valid_mask=valid,
        evidence_version=evidence["evidence_version"],
    )
    scores, labels = flatten_score_and_target_grids(
        raw.score_map, evidence["targets"], valid
    )
    report = run_validation_calibration_pipeline(
        scores, labels, calibration_method=method, min_samples=min_samples,
    )
    # A reopened case must reproduce the same scores from serialized parameters.
    saved = report.model_dump_json()
    restored = ValidationCalibrationReport.model_validate_json(saved)
    grid = apply_calibration_grid(raw.score_map, restored.calibration, valid_mask=valid)
    mask = [
        [ok and score >= restored.threshold.decision_threshold
         for score, ok in zip(row, valid_row, strict=True)]
        for row, valid_row in zip(grid, valid, strict=True)
    ]
    return raw, report, restored, grid, mask


class SnapshotReplayTests(unittest.TestCase):
    def test_repeated_validation_and_reopened_masks(self):
        snapshot = validation_snapshot()
        for method in ("platt", "temperature", "isotonic"):
            with self.subTest(method=method):
                first = replay(snapshot, method)
                raw, report, restored, grid, mask = first
                self.assertEqual(restored, report)
                self.assertTrue(report.calibration.confidence_available)
                self.assertEqual(report.calibration.calibration_method, method)
                self.assertTrue(report.threshold_on_calibrated)
                self.assertEqual(report.threshold.sample_count, 28)
                self.assertEqual(raw.changed_pixel_count, 12)
                self.assertEqual(grid, apply_calibration_grid(
                    raw.score_map, report.calibration, valid_mask=json.loads(snapshot)["valid"]
                ))
                self.assertEqual(grid[0][-1], 1.0)
                self.assertEqual(mask, [[False] * 4 + [True] * 3 + [False]] * 4)
                for _ in range(2):
                    self.assertEqual(replay(snapshot, method), first)

    def test_insufficient_validation_support_replays_raw_fallback(self):
        snapshot = validation_snapshot()
        first = replay(snapshot, "platt", min_samples=29)
        raw, report, restored, grid, mask = first
        self.assertEqual(restored, report)
        self.assertTrue(report.calibration.fallback_used)
        self.assertTrue(report.calibration.fallback_reason)
        self.assertFalse(report.calibration.confidence_available)
        self.assertFalse(report.threshold_on_calibrated)
        self.assertEqual(grid, raw.score_map)
        self.assertEqual(mask, raw.binary_mask)
        self.assertEqual(replay(snapshot, "platt", min_samples=29), first)

    def test_new_evidence_does_not_replace_previous_snapshot(self):
        snapshot = validation_snapshot()
        original = replay(snapshot, "platt")
        revised = json.loads(snapshot)
        revised["evidence_version"] += 1
        revised["valid"][0][6] = False
        updated = replay(json.dumps(revised), "platt")
        self.assertNotEqual(original[0], updated[0])
        self.assertNotEqual(original[1], updated[1])
        self.assertFalse(updated[4][0][6])
        self.assertEqual(replay(snapshot, "platt"), original)

    @unittest.skipUnless(TORCH_AVAILABLE and TORCHVISION_AVAILABLE, "needs torch and torchvision")
    def test_cpu_siamese_replay_after_checkpoint_reload(self):
        # Seed only the synthetic checkpoint. Do not reseed between predictions.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = SiameseUNetResNet34()
            before = torch.zeros(1, 3, 32, 32)
            after = before.clone()
            after[:, :, 8:24, 8:24] = 1
            expected = model.predict_raw_score_map(before, after)
            self.assertTrue(model.training)
            self.assertEqual(tuple(expected.shape), (1, 1, 32, 32))
            self.assertGreater(expected.max().item(), expected.min().item())
            restored = SiameseUNetResNet34()
            restored.load_state_dict(model.state_dict())
            restored.eval()
            for instance in (model, restored):
                actual = instance.predict_raw_score_map(before, after)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertFalse(restored.training)
