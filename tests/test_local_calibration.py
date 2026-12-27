"""Tests covering issue #159 regional/seasonal calibration and release gate."""

from __future__ import annotations

import unittest

from ml.local_calibration import ReleaseCriteriaSpec, evaluate_local_calibration_release


class LocalCalibrationTests(unittest.TestCase):
    def _sample_data(self):
        val_scores = [0.05 + 0.01 * i for i in range(25)] + [0.75 + 0.01 * i for i in range(25)]
        val_targets = [False] * 25 + [True] * 25
        test_records = []
        for idx in range(20):
            region = "21MXN" if idx % 2 == 0 else "20LRR"
            season = "dry" if idx < 10 else "transition"
            target = idx >= 10
            raw = 0.85 if target else 0.08
            test_records.append({"region": region, "season": season, "raw_score": raw, "target": target})
        return val_scores, val_targets, test_records

    def test_independent_test_required_to_enable_case_confidence(self):
        val_scores, val_targets, test_records = self._sample_data()

        blocked = evaluate_local_calibration_release(
            model_version="brazil-forest-loss-1.0.0",
            val_scores=val_scores,
            val_targets=val_targets,
            test_records=test_records,
            independent_test_passed=False,
        )
        self.assertFalse(blocked.release_passed)
        self.assertFalse(blocked.confidence_available)
        self.assertEqual(blocked.score_type, "raw_change_score")
        self.assertTrue(blocked.fallback_policy["rgb_fallback_enabled"])

        released = evaluate_local_calibration_release(
            model_version="brazil-forest-loss-1.0.0",
            val_scores=val_scores,
            val_targets=val_targets,
            test_records=test_records,
            independent_test_passed=True,
            criteria=ReleaseCriteriaSpec(max_slice_ece=0.35, max_slice_brier=0.25, max_fpr=0.05),
        )
        self.assertTrue(released.release_passed)
        self.assertTrue(released.confidence_available)
        self.assertEqual(released.score_type, "calibrated_probability")
        self.assertEqual(len(released.card_sha256), 64)
        self.assertEqual(len(released.regional_slices), 2)
        self.assertEqual(len(released.seasonal_slices), 2)

    def test_excessive_ece_blocks_confidence_with_immutable_reasons(self):
        val_scores, val_targets, test_records = self._sample_data()
        strict = evaluate_local_calibration_release(
            model_version="brazil-forest-loss-1.0.0",
            val_scores=val_scores,
            val_targets=val_targets,
            test_records=test_records,
            independent_test_passed=True,
            criteria=ReleaseCriteriaSpec(max_slice_ece=0.001),
        )
        self.assertFalse(strict.release_passed)
        self.assertFalse(strict.confidence_available)
        self.assertTrue(any("ECE" in reason for reason in strict.blocking_reasons))


if __name__ == "__main__":
    unittest.main()
