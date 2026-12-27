"""Unit tests for unseen-region/season local calibration, release gates, and immutable model card."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from ml.local_calibration import (
    CalibrationEvaluationSample,
    ImmutableModelCard,
    ReleaseGateCriteria,
    apply_case_fallback_policy,
    build_untested_baseline_model_card,
    default_fallback_policy,
    publish_local_calibration_bundle,
    render_immutable_model_card_markdown,
    validate_local_calibration_and_release,
    verify_immutable_model_card,
)
from scripts import validate_local_calibration

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_sample(
    *,
    sample_id: str,
    region: str,
    season: str,
    split: str,
    dates: tuple[str, ...] = ("2025-07-10", "2026-07-12"),
    n_neg: int = 24,
    n_pos: int = 12,
    neg_score: float = 0.22,
    pos_score: float = 0.78,
    valid_prefix_drop: int = 0,
    usable_fraction: float | None = None,
    missing_inputs: tuple[str, ...] = (),
    land_cover_strata: str = "dense_forest",
    rgb_neg_score: float = 0.35,
    rgb_pos_score: float = 0.62,
) -> CalibrationEvaluationSample:
    scores = [neg_score] * n_neg + [pos_score] * n_pos
    targets = [0] * n_neg + [1] * n_pos
    rgb_scores = [rgb_neg_score] * n_neg + [rgb_pos_score] * n_pos
    valid_mask: tuple[bool, ...] | None = None
    if valid_prefix_drop > 0:
        valid_mask = tuple([False] * valid_prefix_drop + [True] * (len(scores) - valid_prefix_drop))
    return CalibrationEvaluationSample(
        sample_id=sample_id,
        region=region,
        season=season,
        split=split,  # type: ignore[arg-type]
        acquired_dates=dates,
        raw_scores=tuple(scores),
        targets=tuple(targets),
        valid_mask=valid_mask,
        usable_fraction=usable_fraction,
        missing_inputs=missing_inputs,
        rgb_fallback_scores=tuple(rgb_scores),
        land_cover_strata=land_cover_strata,
    )


def _passing_unseen_dataset() -> list[CalibrationEvaluationSample]:
    """Validation uses para/rondonia in dry/transition; test uses unseen acre/amapa in wet/q4."""
    return [
        _make_sample(
            sample_id="val_para_dry",
            region="para_xingu",
            season="dry",
            split="val",
            dates=("2024-07-15", "2025-07-20"),
            neg_score=0.35,
            pos_score=0.82,
            land_cover_strata="dense_forest",
        ),
        _make_sample(
            sample_id="val_rondonia_trans",
            region="rondonia_south",
            season="transition",
            split="val",
            dates=("2024-09-01", "2025-09-12"),
            neg_score=0.38,
            pos_score=0.80,
            land_cover_strata="savanna_edge",
        ),
        _make_sample(
            sample_id="test_acre_wet",
            region="acre_west",
            season="wet",
            split="test",
            dates=("2025-12-01", "2026-01-18"),
            neg_score=0.32,
            pos_score=0.84,
            valid_prefix_drop=4,
            usable_fraction=0.88,
            land_cover_strata="dense_forest",
        ),
        _make_sample(
            sample_id="test_amapa_q4",
            region="amapa_north",
            season="q4_post_rain",
            split="test",
            dates=("2025-10-05", "2026-10-25"),
            neg_score=0.34,
            pos_score=0.81,
            valid_prefix_drop=2,
            usable_fraction=0.65,
            missing_inputs=("sentinel1_radar",),
            land_cover_strata="burn_scar",
        ),
    ]


class LocalCalibrationAndReleaseGateTests(unittest.TestCase):
    def test_validation_only_fit_is_invariant_to_test_split_scores(self) -> None:
        base_samples = _passing_unseen_dataset()
        perturbed_samples = [
            s
            if s.split != "test"
            else _make_sample(
                sample_id=s.sample_id,
                region=s.region,
                season=s.season,
                split="test",
                dates=s.acquired_dates,
                neg_score=0.49,
                pos_score=0.51,
            )
            for s in base_samples
        ]
        card_a = validate_local_calibration_and_release(base_samples)
        card_b = validate_local_calibration_and_release(perturbed_samples)

        self.assertEqual(card_a.calibration_fitted_on, "validation_only")
        self.assertEqual(card_a.threshold_selected_on, "validation_only")
        self.assertEqual(card_a.decision_threshold, card_b.decision_threshold)
        self.assertEqual(card_a.calibration_parameters, card_b.calibration_parameters)
        self.assertTrue(card_a.release_gate.passed)
        self.assertTrue(card_a.case_confidence_enabled)
        self.assertFalse(card_b.release_gate.passed)
        self.assertFalse(card_b.case_confidence_enabled)

    def test_unseen_region_and_season_leakage_blocks_release_gate(self) -> None:
        samples = _passing_unseen_dataset()
        # Overlap test region and season with validation split
        leaked = [
            *samples[:-1],
            _make_sample(
                sample_id="test_leaked",
                region="para_xingu",
                season="dry",
                split="test",
                dates=("2025-10-05", "2026-10-25"),
                neg_score=0.30,
                pos_score=0.85,
            ),
        ]
        card = validate_local_calibration_and_release(leaked)
        self.assertFalse(card.split_isolation.unseen_region_verified)
        self.assertFalse(card.split_isolation.unseen_season_verified)
        self.assertEqual(card.split_isolation.overlapping_test_regions, ("para_xingu",))
        self.assertEqual(card.split_isolation.overlapping_test_seasons, ("dry",))
        self.assertFalse(card.release_gate.passed)
        self.assertFalse(card.case_confidence_enabled)
        self.assertIn("unseen_region_holdout", card.release_gate.blocking_failures)
        self.assertIn("unseen_season_holdout", card.release_gate.blocking_failures)

    def test_missing_independent_test_blocks_confidence_fail_closed(self) -> None:
        val_only = [s for s in _passing_unseen_dataset() if s.split == "val"]
        card = validate_local_calibration_and_release(val_only)
        self.assertFalse(card.release_gate.passed)
        self.assertFalse(card.case_confidence_enabled)
        self.assertEqual(card.provenance.calibration.score_type, "raw_change_score")
        self.assertFalse(card.provenance.calibration.confidence_available)
        self.assertIn("independent_test_required", card.release_gate.blocking_failures)
        self.assertTrue(card.fallback_policy.rgb_fallback_enabled)

    def test_duplicate_sample_id_across_splits_raises_error(self) -> None:
        samples = _passing_unseen_dataset()
        dup = _make_sample(
            sample_id="val_para_dry",
            region="acre_north",
            season="wet",
            split="test",
        )
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            validate_local_calibration_and_release([*samples, dup])

    def test_error_slices_and_uncertainty_report_populate_all_dimensions(self) -> None:
        card = validate_local_calibration_and_release(
            _passing_unseen_dataset(),
            bootstrap_resamples=60,
            bootstrap_seed=17,
        )
        self.assertTrue(card.release_gate.passed)
        slices = card.error_slices
        self.assertIsNotNone(slices.pooled_test_metrics)
        self.assertEqual([s.slice_key for s in slices.by_region], ["acre_west", "amapa_north"])
        self.assertEqual([s.slice_key for s in slices.by_season], ["q4_post_rain", "wet"])
        self.assertEqual(len(slices.by_region_season), 2)
        self.assertEqual(
            [s.slice_key for s in slices.by_visibility],
            ["clear_ge_70pct", "low_visibility_lt_70pct"],
        )
        self.assertEqual(
            [s.slice_key for s in slices.by_land_cover_strata],
            ["burn_scar", "dense_forest"],
        )
        self.assertIsNotNone(slices.worst_f1_slice)
        self.assertIsNotNone(slices.worst_ece_slice)
        self.assertIsNotNone(slices.pooled_test_metrics.rgb_fallback_f1)

        unc = card.uncertainty_report
        self.assertEqual(unc.valid_pixel_count, 66)
        self.assertEqual(unc.excluded_pixel_count, 6)
        self.assertEqual(unc.low_visibility_sample_count, 1)
        self.assertEqual(unc.missing_inputs_counts, {"sentinel1_radar": 1})
        self.assertEqual(unc.source_dates.min_acquired_date, "2024-07-15")
        self.assertEqual(unc.source_dates.max_acquired_date, "2026-10-25")
        self.assertEqual(len(unc.bootstrap_intervals), 3)
        for interval in unc.bootstrap_intervals:
            self.assertLessEqual(interval.ci_lower_95, interval.ci_upper_95)
        self.assertIsNotNone(unc.max_calibration_error)
        self.assertIsNotNone(unc.mean_predictive_entropy_bits)
        self.assertIsNotNone(card.validation_stability)
        self.assertEqual(
            set(card.validation_stability.leave_one_region_out_ece),
            {"para_xingu", "rondonia_south"},
        )

    def test_release_gate_blocks_when_calibration_or_slice_floor_fails(self) -> None:
        samples = _passing_unseen_dataset()
        # Replace second test region with noisy predictions (~0.5 F1) to trigger slice floor.
        noisy_samples = [
            *samples[:-1],
            CalibrationEvaluationSample(
                sample_id="test_amapa_noisy",
                region="amapa_north",
                season="q4_post_rain",
                split="test",
                acquired_dates=("2025-10-05", "2026-10-25"),
                raw_scores=tuple([0.85] * 6 + [0.25] * 18 + [0.82] * 6 + [0.22] * 6),
                targets=tuple([0] * 24 + [1] * 12),
                land_cover_strata="burn_scar",
            ),
        ]
        strict = ReleaseGateCriteria(max_test_ece=0.001, min_slice_f1=0.75)
        card = validate_local_calibration_and_release(
            noisy_samples,
            criteria=strict,
        )
        self.assertFalse(card.release_gate.passed)
        self.assertFalse(card.case_confidence_enabled)
        self.assertIn("independent_test_calibration", card.release_gate.blocking_failures)
        self.assertIn("slice_floor_f1", card.release_gate.blocking_failures)
        self.assertFalse(card.provenance.calibration.confidence_available)
        self.assertEqual(card.provenance.calibration.score_type, "raw_change_score")


class FallbackPolicyAndImmutableCardTests(unittest.TestCase):
    def test_fallback_policy_enforces_unseen_visibility_rgb_and_non_illegality(self) -> None:
        passing_card = validate_local_calibration_and_release(_passing_unseen_dataset())
        self.assertTrue(passing_card.case_confidence_enabled)

        # 1) Clear, tested unseen-region/season case enables calibrated confidence
        clear_tested = apply_case_fallback_policy(
            case_id="CASE_ACRE_01",
            region="acre_west",
            season="wet",
            raw_score=0.84,
            usable_fraction=0.92,
            model_card=passing_card,
        )
        self.assertTrue(clear_tested.confidence_payload.confidence_available)
        self.assertEqual(clear_tested.confidence_payload.score_type, "calibrated_probability")
        self.assertEqual(clear_tested.queue_recommendation, "ranked")
        self.assertIn("never establish illegality", clear_tested.non_illegality_statement.lower())

        # 2) Untested region/season suppresses confidence fail-closed
        untested_region = apply_case_fallback_policy(
            case_id="CASE_MATO_01",
            region="mato_grosso_east",
            season="wet",
            raw_score=0.84,
            usable_fraction=0.92,
            model_card=passing_card,
        )
        self.assertFalse(untested_region.confidence_payload.confidence_available)
        self.assertEqual(untested_region.confidence_payload.score_type, "raw_change_score")
        self.assertIn("untested_region_or_season", untested_region.triggered_rules)

        # 3) Low visibility (< 70%) routes to needs_clearer_imagery and suppresses confidence
        cloudy = apply_case_fallback_policy(
            case_id="CASE_ACRE_CLOUDY",
            region="acre_west",
            season="wet",
            raw_score=0.84,
            usable_fraction=0.55,
            model_card=passing_card,
        )
        self.assertEqual(cloudy.queue_recommendation, "needs_clearer_imagery")
        self.assertFalse(cloudy.confidence_payload.confidence_available)
        self.assertIn("low_usable_visibility", cloudy.triggered_rules)

        # 4) Missing inputs / unavailable weights fall back to RGB baseline raw score
        rgb_fallback = apply_case_fallback_policy(
            case_id="CASE_ACRE_RGB",
            region="acre_west",
            season="wet",
            raw_score=0.84,
            rgb_fallback_score=0.61,
            usable_fraction=0.90,
            model_card=passing_card,
            model_available=False,
            missing_inputs=("siamese_weights",),
        )
        self.assertEqual(rgb_fallback.active_model_name, "rgb_diff_baseline")
        self.assertEqual(rgb_fallback.effective_score, 0.61)
        self.assertFalse(rgb_fallback.confidence_payload.confidence_available)
        self.assertIn("missing_required_inputs_or_weights", rgb_fallback.triggered_rules)

        # 5) Empty predicted mask never auto-dismisses
        empty_mask = apply_case_fallback_policy(
            case_id="CASE_ACRE_EMPTY",
            region="acre_west",
            season="wet",
            raw_score=0.05,
            usable_fraction=0.95,
            model_card=passing_card,
            predicted_mask_nonempty=False,
        )
        self.assertEqual(empty_mask.queue_recommendation, "open_review")
        self.assertIn("empty_change_mask", empty_mask.triggered_rules)

    def test_immutable_model_card_detects_tampering_and_local_paths(self) -> None:
        card = validate_local_calibration_and_release(_passing_unseen_dataset())
        verified = verify_immutable_model_card(card)
        self.assertEqual(verified.card_sha256, card.card_sha256)

        with self.assertRaises(ValidationError):
            card.case_confidence_enabled = False  # type: ignore[misc]

        tampered = card.model_dump(mode="json")
        tampered["decision_threshold"] = 0.01
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            verify_immutable_model_card(tampered)

        with self.assertRaisesRegex(ValueError, "directory separators"):
            validate_local_calibration_and_release(
                _passing_unseen_dataset(),
                checkpoint_ref="weights/private_model.pt",
            )

        with self.assertRaisesRegex(ValueError, "illegality"):
            policy = default_fallback_policy()
            policy.model_copy(update={"non_illegality_statement": "flags change only"})
            type(policy).model_validate(
                {**policy.model_dump(), "non_illegality_statement": "flags change only"}
            )

    def test_checked_in_baseline_card_and_markdown_verify_cleanly(self) -> None:
        json_path = REPO_ROOT / "ml" / "local_calibration_card.json"
        md_path = REPO_ROOT / "ml" / "LOCAL_CALIBRATION_MODEL_CARD.md"
        card = validate_local_calibration.verify_card_files(json_path, md_path)
        self.assertFalse(card.case_confidence_enabled)
        self.assertFalse(card.release_gate.passed)
        self.assertTrue(card.fallback_policy.rgb_fallback_enabled)
        self.assertTrue(card.private_data_excluded)

        expected = build_untested_baseline_model_card()
        self.assertEqual(card.card_sha256, expected.card_sha256)
        self.assertEqual(render_immutable_model_card_markdown(card), md_path.read_text(encoding="utf-8"))

    def test_cli_bundle_export_and_require_gate_pass_exit_codes(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload_path = root / "eval.json"
            payload_path.write_text(
                json.dumps(
                    {
                        "samples": [s.model_dump(mode="json") for s in _passing_unseen_dataset()],
                        "calibration_method": "platt",
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "release_bundle"
            rc = validate_local_calibration.main(
                ["--run-json", str(payload_path), "--out", str(out_dir), "--require-gate-pass"]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "local_calibration_card.json").is_file())
            self.assertTrue((out_dir / "LOCAL_CALIBRATION_MODEL_CARD.md").is_file())
            self.assertTrue((out_dir / "error_uncertainty_report.json").is_file())

            verify_rc = validate_local_calibration.main(
                [
                    "--verify-card",
                    str(out_dir / "local_calibration_card.json"),
                    "--verify-markdown",
                    str(out_dir / "LOCAL_CALIBRATION_MODEL_CARD.md"),
                    "--require-gate-pass",
                ]
            )
            self.assertEqual(verify_rc, 0)

            # Mutating exported JSON causes verification failure
            corrupted = json.loads((out_dir / "local_calibration_card.json").read_text(encoding="utf-8"))
            corrupted["model_id"] = "tampered_model"
            (out_dir / "local_calibration_card.json").write_text(
                json.dumps(corrupted), encoding="utf-8"
            )
            bad_rc = validate_local_calibration.main(
                ["--verify-card", str(out_dir / "local_calibration_card.json")]
            )
            self.assertEqual(bad_rc, 1)

            # Blocked baseline card returns exit code 2 when --require-gate-pass is set
            blocked_rc = validate_local_calibration.main(
                [
                    "--verify-card",
                    str(REPO_ROOT / "ml" / "local_calibration_card.json"),
                    "--require-gate-pass",
                ]
            )
            self.assertEqual(blocked_rc, 2)

            # publish_local_calibration_bundle refuses overwrite unless requested
            card = ImmutableModelCard.model_validate(
                build_untested_baseline_model_card().model_dump(mode="python")
            )
            with self.assertRaises(FileExistsError):
                publish_local_calibration_bundle(card, out_dir, overwrite=False)


if __name__ == "__main__":
    unittest.main()
