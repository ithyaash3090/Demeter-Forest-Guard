"""Unit tests for validation-only threshold selection and probability calibration (P3-T1)."""

from __future__ import annotations

import json
import math
import unittest

from pydantic import ValidationError

from ml.calibration import (
    CalibrationResult,
    ValidationCalibrationReport,
    apply_calibration,
    apply_calibration_grid,
    compute_calibration_metrics,
    fit_probability_calibration,
    flatten_score_and_target_grids,
    run_validation_calibration_pipeline,
    select_validation_threshold,
)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _make_miscalibrated_validation_set() -> tuple[list[float], list[int]]:
    """Build deterministic overconfident/shifted scores and binary labels."""
    scores: list[float] = []
    targets: list[int] = []
    # True underlying logit = 1.1 * x - 0.8, while raw model outputs sigmoid(2.8 * x + 0.6)
    for idx in range(120):
        x = -2.0 + (4.0 * idx / 119.0)
        raw_prob = _sigmoid(2.8 * x + 0.6)
        true_prob = _sigmoid(1.5 * x - 0.8)
        # Deterministic stratified labels matching true_prob locally
        label = 1 if (idx % 10) / 10.0 < true_prob else 0
        scores.append(round(raw_prob, 6))
        targets.append(label)
    return scores, targets


class ValidationSplitGuardrailTests(unittest.TestCase):
    def test_rejects_non_validation_splits(self) -> None:
        scores = [0.1, 0.2, 0.8, 0.9]
        targets = [0, 0, 1, 1]
        for bad_split in ("train", "test"):
            with self.assertRaises(ValueError):
                select_validation_threshold(scores, targets, split=bad_split)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                fit_probability_calibration(scores, targets, split=bad_split)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_validation_calibration_pipeline(scores, targets, split=bad_split)  # type: ignore[arg-type]


class ThresholdSelectionTests(unittest.TestCase):
    def test_selects_optimal_f1_and_iou_thresholds(self) -> None:
        scores = [0.05, 0.15, 0.25, 0.35, 0.62, 0.72, 0.88, 0.94]
        targets = [0, 0, 0, 1, 1, 1, 1, 1]
        res_f1 = select_validation_threshold(
            scores,
            targets,
            objective="f1",
            candidate_thresholds=[0.2, 0.3, 0.4, 0.6, 0.8],
        )
        self.assertEqual(res_f1.decision_threshold, 0.3)
        self.assertEqual(res_f1.threshold_selected_on, "validation_only")
        self.assertEqual(res_f1.metrics.f1, 1.0)
        self.assertEqual(res_f1.metrics.iou, 1.0)
        self.assertEqual(res_f1.metrics.false_positive_rate, 0.0)

        res_youden = select_validation_threshold(
            scores,
            targets,
            objective="youden_j",
            candidate_thresholds=[0.2, 0.3, 0.5, 0.8],
        )
        self.assertEqual(res_youden.decision_threshold, 0.3)
        self.assertEqual(res_youden.objective_value, 1.0)

    def test_max_fpr_constraint_and_infeasible_error(self) -> None:
        scores = [0.1, 0.4, 0.45, 0.7, 0.9]
        targets = [0, 0, 1, 1, 1]
        constrained = select_validation_threshold(
            scores,
            targets,
            candidate_thresholds=[0.35, 0.42, 0.65],
            max_fpr=0.0,
        )
        self.assertEqual(constrained.decision_threshold, 0.42)
        self.assertEqual(constrained.metrics.false_positive_rate, 0.0)

        with self.assertRaises(ValueError):
            select_validation_threshold(
                scores,
                targets,
                candidate_thresholds=[0.1, 0.3],
                max_fpr=0.0,
            )

    def test_tie_breaking_prefers_threshold_closest_to_half(self) -> None:
        scores = [0.1, 0.9]
        targets = [0, 1]
        res = select_validation_threshold(
            scores,
            targets,
            candidate_thresholds=[0.2, 0.5, 0.8],
        )
        self.assertEqual(res.decision_threshold, 0.5)

    def test_flatten_grid_excludes_invalid_pixels(self) -> None:
        score_map = [[0.9, 0.1], [0.8, 0.2]]
        targets = [[1, 0], [0, 0]]
        valid_mask = [[True, True], [False, True]]
        flat_s, flat_t = flatten_score_and_target_grids(score_map, targets, valid_mask)
        self.assertEqual(flat_s, [0.9, 0.1, 0.2])
        self.assertEqual(flat_t, [1, 0, 0])
        res = select_validation_threshold(flat_s, flat_t, candidate_thresholds=[0.5])
        self.assertEqual(res.metrics.fp, 0)
        self.assertEqual(res.sample_count, 3)


class ProbabilityCalibrationTests(unittest.TestCase):
    def test_platt_calibration_improves_miscalibrated_scores_and_round_trips(self) -> None:
        scores, targets = _make_miscalibrated_validation_set()
        cal = fit_probability_calibration(scores, targets, method="platt")
        self.assertTrue(cal.confidence_available)
        self.assertEqual(cal.score_type, "calibrated_probability")
        self.assertEqual(cal.calibration_method, "platt")
        self.assertEqual(cal.calibration_fitted_on, "validation_only")
        self.assertFalse(cal.fallback_used)
        self.assertIsNotNone(cal.parameters)
        self.assertIsNotNone(cal.calibrated_metrics)
        self.assertGreater(cal.log_loss_improvement or 0.0, 0.0)
        self.assertGreater(cal.brier_improvement or 0.0, 0.0)

        calibrated = apply_calibration(scores, cal)
        # Verify monotonicity across strictly increasing input scores
        for prev, curr in zip(calibrated, calibrated[1:]):
            self.assertLessEqual(prev, curr)

        restored = CalibrationResult.model_validate(json.loads(cal.model_dump_json()))
        self.assertEqual(restored, cal)

    def test_temperature_scaling_improves_overconfident_scores(self) -> None:
        scores, targets = _make_miscalibrated_validation_set()
        cal = fit_probability_calibration(scores, targets, method="temperature")
        self.assertTrue(cal.confidence_available)
        self.assertEqual(cal.calibration_method, "temperature")
        assert cal.parameters is not None
        self.assertEqual(cal.parameters.method, "temperature")
        self.assertGreater(cal.parameters.temperature, 1.0)
        self.assertGreater(cal.log_loss_improvement or 0.0, 0.0)

    def test_isotonic_regression_is_monotonic_and_improves_fit(self) -> None:
        scores, targets = _make_miscalibrated_validation_set()
        cal = fit_probability_calibration(scores, targets, method="isotonic")
        self.assertTrue(cal.confidence_available)
        self.assertEqual(cal.calibration_method, "isotonic")
        assert cal.parameters is not None
        self.assertEqual(cal.parameters.method, "isotonic")
        ys = cal.parameters.y_values
        self.assertTrue(all(a <= b for a, b in zip(ys, ys[1:])))
        self.assertGreater(cal.brier_improvement or 0.0, 0.0)

    def test_fallback_for_none_method_small_sample_and_single_class(self) -> None:
        scores, targets = _make_miscalibrated_validation_set()

        none_cal = fit_probability_calibration(scores, targets, method="none")
        self.assertFalse(none_cal.confidence_available)
        self.assertEqual(none_cal.score_type, "raw_change_score")
        self.assertTrue(none_cal.fallback_used)
        self.assertEqual(apply_calibration([0.2, 0.8], none_cal), [0.2, 0.8])

        small_cal = fit_probability_calibration(
            scores[:10], targets[:10], method="platt", min_samples=20
        )
        self.assertFalse(small_cal.confidence_available)
        self.assertTrue(small_cal.fallback_used)
        self.assertIn("Insufficient", small_cal.fallback_reason or "")

        single_class = fit_probability_calibration([0.1] * 25, [0] * 25, method="platt")
        self.assertFalse(single_class.confidence_available)
        self.assertTrue(single_class.fallback_used)
        self.assertIn("single class", single_class.fallback_reason or "")

        with self.assertRaises(ValueError):
            fit_probability_calibration(
                [0.1] * 25, [0] * 25, method="platt", allow_fallback=False
            )

    def test_fallback_when_calibration_does_not_improve(self) -> None:
        # Inverted scores force negative Platt slope -> safe uncalibrated fallback
        scores = [0.05 + (0.9 * i / 39.0) for i in range(40)]
        targets = [1 if i < 20 else 0 for i in range(40)]
        cal = fit_probability_calibration(scores, targets, method="platt")
        self.assertFalse(cal.confidence_available)
        self.assertTrue(cal.fallback_used)
        self.assertEqual(cal.calibration_method, "none")
        self.assertEqual(cal.calibration_fitted_on, "none")

    def test_apply_calibration_grid_preserves_invalid_pixels(self) -> None:
        scores, targets = _make_miscalibrated_validation_set()
        cal = fit_probability_calibration(scores, targets, method="temperature")
        grid = [[0.2, 0.9], [0.5, 0.8]]
        valid_mask = [[True, False], [True, True]]
        out = apply_calibration_grid(grid, cal, valid_mask=valid_mask)
        self.assertEqual(out[0][1], 0.9)  # masked pixel untouched
        self.assertNotEqual(out[0][0], 0.2)  # valid pixel calibrated

    def test_pipeline_report_converts_to_ml_config_contract(self) -> None:
        scores, targets = _make_miscalibrated_validation_set()
        report = run_validation_calibration_pipeline(
            scores,
            targets,
            calibration_method="platt",
            threshold_objective="f1",
        )
        cfg = report.to_ml_calibration_config()
        self.assertTrue(cfg.confidence_available)
        self.assertEqual(cfg.score_type, "calibrated_probability")
        self.assertEqual(cfg.calibration_method, "platt")
        self.assertEqual(cfg.calibration_fitted_on, "validation_only")
        self.assertEqual(cfg.threshold_selected_on, "validation_only")

        fallback_report = run_validation_calibration_pipeline(
            scores[:8],
            targets[:8],
            calibration_method="platt",
            threshold_objective="iou",
            min_samples=20,
        )
        fallback_cfg = fallback_report.to_ml_calibration_config()
        self.assertFalse(fallback_cfg.confidence_available)
        self.assertEqual(fallback_cfg.score_type, "raw_change_score")
        self.assertEqual(fallback_cfg.calibration_method, "none")
        self.assertEqual(fallback_cfg.calibration_fitted_on, "none")
        self.assertFalse(fallback_report.threshold_on_calibrated)

        restored = ValidationCalibrationReport.model_validate(
            json.loads(report.model_dump_json())
        )
        self.assertEqual(restored, report)

    def test_calibration_result_guardrail_rejects_invalid_combinations(self) -> None:
        with self.assertRaises(ValidationError):
            CalibrationResult(
                score_type="calibrated_probability",
                confidence_available=False,
                calibration_method="none",
                calibration_fitted_on="none",
                requested_method="platt",
                fallback_used=True,
                fallback_reason="bad",
                sample_count=10,
            )

    def test_reliability_bins_sum_to_sample_count(self) -> None:
        metrics = compute_calibration_metrics(
            [0.0, 0.25, 0.5, 0.75, 1.0],
            [0, 0, 1, 1, 1],
            n_bins=5,
        )
        self.assertEqual(sum(b.count for b in metrics.reliability_bins), 5)
        self.assertEqual(metrics.positive_count, 3)
        self.assertEqual(metrics.negative_count, 2)


if __name__ == "__main__":
    unittest.main()
