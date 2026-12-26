"""Unit tests for Phase 3 Task 2 confidence-availability gating (P3-T2)."""

from __future__ import annotations

import json
import math
import unittest

from pydantic import ValidationError

from backend.evidence import evaluate_raw_counts
from backend.triage import route_case_queue
from ml import (
    CALIBRATED_CONFIDENCE_LABEL,
    CHANGE_SCORE_ONLY_LABEL,
    ConfidenceDisplayPayload,
    ThresholdAndCalibrationConfig,
    apply_confidence_gate_to_case_dict,
    confidence_payload_from_change_map,
    confidence_payload_from_contract,
    format_score_display_text,
    resolve_confidence_availability,
    summarize_confidence_availability,
)
from ml.change_map_contract import (
    DEFAULT_UNAVAILABLE_REASON,
    ChangeMapContract,
    ChangeMapGrid,
    build_default_uncalibrated_contract,
)
from ml.compare_change_maps import ChangeMapSummary, SideBySideComparison
from ml.rgb_diff import compute_rgb_diff


def _calibrated_config(
    method: str = "platt",
) -> ThresholdAndCalibrationConfig:
    return ThresholdAndCalibrationConfig(
        score_type="calibrated_probability",
        decision_threshold=0.45,
        threshold_selected_on="validation_only",
        calibration_method=method,  # type: ignore[arg-type]
        calibration_fitted_on="validation_only",
        confidence_available=True,
    )


class ConfidenceAvailabilityTests(unittest.TestCase):
    def test_uncalibrated_run_displays_change_score_only(self) -> None:
        payload = resolve_confidence_availability(0.7345678, case_id="BR051")
        self.assertFalse(payload.confidence_available)
        self.assertEqual(payload.display_mode, "change_score_only")
        self.assertEqual(payload.display_label, CHANGE_SCORE_ONLY_LABEL)
        self.assertEqual(payload.score_type, "raw_change_score")
        self.assertAlmostEqual(payload.raw_change_score, 0.734568)
        self.assertIsNone(payload.calibrated_confidence)
        self.assertEqual(payload.calibration_status, "uncalibrated")
        self.assertEqual(payload.confidence_reason, DEFAULT_UNAVAILABLE_REASON)
        self.assertEqual(
            format_score_display_text(payload),
            f"Change score: 0.735 ({CHANGE_SCORE_ONLY_LABEL})",
        )

    def test_candidate_confidence_suppressed_when_uncalibrated(self) -> None:
        payload = resolve_confidence_availability(
            0.81,
            case_id="BR012",
            candidate_confidence=0.92,
        )
        self.assertFalse(payload.confidence_available)
        self.assertIsNone(payload.calibrated_confidence)
        self.assertEqual(payload.display_mode, "change_score_only")
        self.assertEqual(payload.calibration_status, "rejected_unvalidated")
        self.assertIn("suppressed", payload.confidence_reason or "")

    def test_unvalidated_calibration_config_fails_closed(self) -> None:
        cfg = _calibrated_config("isotonic")
        payload = resolve_confidence_availability(
            0.62,
            case_id="BR012",
            model_name="siamese_unet_resnet34",
            calibration=cfg,
            candidate_confidence=0.77,
            calibration_validated=False,
        )
        self.assertFalse(payload.confidence_available)
        self.assertIsNone(payload.calibrated_confidence)
        self.assertEqual(payload.display_mode, "change_score_only")
        self.assertEqual(payload.calibration_status, "rejected_unvalidated")
        self.assertEqual(payload.calibration_method, "isotonic")
        self.assertEqual(payload.calibration_fitted_on, "validation_only")
        self.assertFalse(payload.calibration_validated)
        self.assertIn("validation verification", payload.confidence_reason or "")

    def test_validated_calibration_enables_confidence_display(self) -> None:
        cfg = _calibrated_config("temperature")
        payload = resolve_confidence_availability(
            0.68,
            case_id="BR012",
            model_name="siamese_unet_resnet34",
            decision_threshold=cfg.decision_threshold,
            calibration=cfg,
            candidate_confidence=0.8124,
            calibration_validated=True,
        )
        self.assertTrue(payload.confidence_available)
        self.assertEqual(payload.display_mode, "change_score_and_confidence")
        self.assertEqual(payload.display_label, CALIBRATED_CONFIDENCE_LABEL)
        self.assertEqual(payload.score_type, "calibrated_probability")
        self.assertAlmostEqual(payload.calibrated_confidence or 0.0, 0.8124)
        self.assertIsNone(payload.confidence_reason)
        self.assertEqual(payload.calibration_status, "validation_calibrated")
        self.assertEqual(
            format_score_display_text(payload),
            "Change score: 0.680 | Calibrated confidence: 81.2%",
        )

        # Confirm clean JSON round-trip.
        restored = ConfidenceDisplayPayload.model_validate(
            json.loads(payload.model_dump_json())
        )
        self.assertEqual(restored, payload)

    def test_missing_or_invalid_candidate_probability_falls_back(self) -> None:
        cfg = _calibrated_config("platt")
        for bad_candidate in (None, -0.1, 1.2, math.nan, math.inf, True):
            with self.subTest(bad_candidate=bad_candidate):
                payload = resolve_confidence_availability(
                    0.5,
                    calibration=cfg,
                    candidate_confidence=bad_candidate,  # type: ignore[arg-type]
                    calibration_validated=True,
                )
                self.assertFalse(payload.confidence_available)
                self.assertIsNone(payload.calibrated_confidence)
                self.assertEqual(payload.calibration_status, "rejected_unvalidated")

    def test_invalid_raw_change_score_raises_value_error(self) -> None:
        for bad_score in (-0.01, 1.01, math.nan, math.inf):
            with self.subTest(bad_score=bad_score):
                with self.assertRaises(ValueError):
                    resolve_confidence_availability(bad_score)

    def test_model_validator_rejects_inconsistent_payloads(self) -> None:
        with self.assertRaises(ValidationError):
            ConfidenceDisplayPayload(
                model_name="rgb_diff_baseline",
                raw_change_score=0.4,
                score_type="raw_change_score",
                confidence_available=False,
                display_mode="change_score_only",
                display_label=CHANGE_SCORE_ONLY_LABEL,
                calibrated_confidence=0.4,
                confidence_reason="not calibrated",
                calibration_status="uncalibrated",
            )
        with self.assertRaises(ValidationError):
            ConfidenceDisplayPayload(
                model_name="siamese_unet_resnet34",
                raw_change_score=0.4,
                score_type="calibrated_probability",
                confidence_available=True,
                display_mode="change_score_and_confidence",
                display_label=CALIBRATED_CONFIDENCE_LABEL,
                calibrated_confidence=0.6,
                calibration_status="validation_calibrated",
                calibration_method="platt",
                calibration_fitted_on="validation_only",
                calibration_validated=False,
            )

    def test_adapters_for_rgb_diff_and_side_by_side_comparison(self) -> None:
        before = [[(20, 120, 20), (20, 120, 20)]]
        after = [[(220, 30, 30), (20, 120, 20)]]
        rgb = compute_rgb_diff(before, after, decision_threshold=0.4)

        rgb_payload = confidence_payload_from_change_map(
            rgb, case_id="BR051", candidate_confidence=0.88
        )
        self.assertFalse(rgb_payload.confidence_available)
        self.assertEqual(rgb_payload.model_name, "rgb_diff_baseline")
        self.assertEqual(rgb_payload.display_mode, "change_score_only")
        self.assertIsNone(rgb_payload.calibrated_confidence)
        self.assertAlmostEqual(rgb_payload.raw_change_score, rgb.raw_change_score)

        # SideBySideComparison with Siamese unavailable falls back to RGB summary.
        comparison = SideBySideComparison(
            case_id="para_hotspot_xingu",
            pair_label="A->B",
            width=2,
            height=1,
            rgb_diff=ChangeMapSummary.from_rgb_diff(rgb),
            siamese_unet=None,
            siamese_available=False,
            siamese_unavailable_reason="PyTorch unavailable",
        )
        comp_payload = confidence_payload_from_change_map(comparison)
        self.assertEqual(comp_payload.case_id, "para_hotspot_xingu")
        self.assertEqual(comp_payload.model_name, "rgb_diff_baseline")
        self.assertFalse(comp_payload.confidence_available)
        self.assertEqual(comp_payload.display_mode, "change_score_only")

    def test_empty_mask_rgb_diff_stays_change_score_only(self) -> None:
        before = [[(10, 10, 10), (20, 20, 20)]]
        after = [[(10, 10, 10), (20, 20, 20)]]
        valid_mask = [[False, False]]
        rgb = compute_rgb_diff(before, after, valid_mask=valid_mask)
        payload = confidence_payload_from_change_map(rgb, case_id="EMPTY-MASK")
        self.assertEqual(payload.raw_change_score, 0.0)
        self.assertFalse(payload.confidence_available)
        self.assertIsNone(payload.calibrated_confidence)
        self.assertEqual(payload.display_mode, "change_score_only")

    def test_adapter_for_change_map_contract(self) -> None:
        uncal = build_default_uncalibrated_contract(
            "para_hotspot_xingu", crs="EPSG:32722", size=(512, 512)
        )
        p_uncal = confidence_payload_from_contract(
            uncal, raw_change_score=0.55, candidate_confidence=0.9
        )
        self.assertFalse(p_uncal.confidence_available)
        self.assertIsNone(p_uncal.calibrated_confidence)

        cal_contract = ChangeMapContract(
            case_id="BR012",
            model_name="siamese_unet_resnet34",
            grid=ChangeMapGrid(crs="EPSG:32721", size=(256, 256), pixel_size_m=10.0),
            score_type="calibrated_probability",
            confidence_available=True,
            decision_threshold=0.45,
        )
        p_cal = confidence_payload_from_contract(
            cal_contract,
            raw_change_score=0.6,
            candidate_confidence=0.79,
            calibration_method="platt",
            calibration_fitted_on="validation_only",
            calibration_validated=True,
        )
        self.assertTrue(p_cal.confidence_available)
        self.assertAlmostEqual(p_cal.calibrated_confidence or 0.0, 0.79)

    def test_apply_confidence_gate_to_case_dict_is_non_mutating(self) -> None:
        original = {
            "case_id": "BR051",
            "model_score": 0.72,
            "calibrated_confidence": 0.91,
            "confidence_available": True,
        }
        gated = apply_confidence_gate_to_case_dict(original)
        self.assertEqual(original["calibrated_confidence"], 0.91)
        self.assertEqual(gated["model_score"], 0.72)
        self.assertFalse(gated["confidence_available"])
        self.assertEqual(gated["display_mode"], "change_score_only")
        self.assertEqual(gated["display_label"], CHANGE_SCORE_ONLY_LABEL)
        self.assertIsNone(gated["calibrated_confidence"])
        self.assertIsNotNone(gated["confidence_note"])

        missing_score = apply_confidence_gate_to_case_dict(
            {"case_id": "NO-SCORE", "model_score": None, "calibrated_confidence": 0.5}
        )
        self.assertFalse(missing_score["confidence_available"])
        self.assertEqual(missing_score["display_mode"], "change_score_only")
        self.assertIsNone(missing_score["calibrated_confidence"])

    def test_summary_and_backend_triage_integration(self) -> None:
        p1 = resolve_confidence_availability(0.4, case_id="BR051")
        p2 = resolve_confidence_availability(
            0.7, case_id="para_hotspot_xingu", candidate_confidence=0.8
        )
        p3 = resolve_confidence_availability(
            0.8,
            case_id="BR012",
            calibration=_calibrated_config("platt"),
            candidate_confidence=0.84,
            calibration_validated=True,
        )
        summary = summarize_confidence_availability([p1, p2, p3])
        self.assertEqual(summary.total_runs, 3)
        self.assertEqual(summary.change_score_only_count, 2)
        self.assertEqual(summary.calibrated_confidence_count, 1)
        self.assertEqual(summary.rejected_unvalidated_count, 1)

        evaluation = evaluate_raw_counts(
            total_pixels=1000,
            usable_ab_pixels=960,
            flagged=100,
            visible=92,
            persistent=81,
            has_followup=True,
        )
        routing_uncal = route_case_queue(
            evaluation,
            calibrated_confidence=p1.calibrated_confidence,
            confidence_available=p1.confidence_available,
            confidence_note=p1.confidence_reason,
        )
        self.assertTrue(routing_uncal.priority_allowed)
        self.assertFalse(routing_uncal.confidence_available)
        self.assertIsNone(routing_uncal.calibrated_confidence)
        self.assertEqual(routing_uncal.confidence_note, DEFAULT_UNAVAILABLE_REASON)

        routing_cal = route_case_queue(
            evaluation,
            calibrated_confidence=p3.calibrated_confidence,
            confidence_available=p3.confidence_available,
            confidence_note=p3.confidence_reason,
        )
        self.assertTrue(routing_cal.confidence_available)
        self.assertAlmostEqual(routing_cal.calibrated_confidence or 0.0, 0.84)


if __name__ == "__main__":
    unittest.main()
