"""Unit tests for blinded second-review schema, confounder adjudication, and #148 small-clearing audits."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, date, datetime
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from ml.blinded_validation import (
    AdjudicationRecord,
    AdjudicationTracker,
    BlindedReviewPair,
    ExternalReferenceInput,
    ReviewerInterpretation,
    _patch_counts_numpy,
    build_blinded_review_packet,
    compute_cohens_kappa,
    export_blinded_validation_report,
    make_blinded_token,
    render_blinded_validation_markdown,
)
from ml.blinded_validation import main as blinded_cli_main
from ml.rgb_diff import compute_rgb_diff


def _ts(hour: int = 12) -> datetime:
    return datetime(2026, 12, 27, hour, 0, 0, tzinfo=UTC)


def _sample_reference(
    ref_id: str = "REF-NICFI-001",
    *,
    missing_inputs: list[str] | None = None,
) -> ExternalReferenceInput:
    return ExternalReferenceInput(
        reference_id=ref_id,
        source_provider="NICFI-Planet-Licensed",
        license_name="NICFI Planet Level 1 Non-Commercial",
        license_reference="https://www.planet.com/nicfi/",
        attribution="Planet Labs PBC / NICFI Program (external local reference only)",
        permitted_for_validation=True,
        private_data_excluded_from_git=True,
        source_dates=[date(2025, 7, 15), date(2026, 7, 20)],
        acquisition_window_start=date(2025, 7, 1),
        acquisition_window_end=date(2026, 8, 1),
        spatial_resolution_m=4.77,
        archive_sha256="a" * 64,
        missing_inputs=list(missing_inputs or ["field_plot_polygon"]),
        limitations=["4.77 m mosaic resampled independently of Sentinel-2 10 m grid."],
    )


class ExternalReferenceSchemaTests(unittest.TestCase):
    def test_rejects_unpermitted_or_git_committed_private_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, "permitted_for_validation"):
            ExternalReferenceInput(
                reference_id="REF-BAD-1",
                source_provider="RestrictedPartner",
                license_name="Private",
                license_reference="internal://restricted",
                attribution="Partner",
                permitted_for_validation=False,
                private_data_excluded_from_git=True,
                source_dates=[date(2026, 6, 1)],
            )

        with self.assertRaisesRegex(ValueError, "excluded from Git"):
            ExternalReferenceInput(
                reference_id="REF-BAD-2",
                source_provider="RestrictedPartner",
                license_name="Licensed",
                license_reference="https://example.org/license",
                attribution="Partner",
                permitted_for_validation=True,
                private_data_excluded_from_git=False,
                source_dates=[date(2026, 6, 1)],
            )

    def test_rejects_bad_dates_bad_sha256_and_illegality_inference(self) -> None:
        with self.assertRaisesRegex(ValueError, "acquisition_window_start"):
            ExternalReferenceInput(
                reference_id="REF-DATE-1",
                source_provider="PRODES",
                license_name="CC-BY-4.0",
                license_reference="https://terrabrasilis.dpi.inpe.br/",
                attribution="INPE PRODES",
                permitted_for_validation=True,
                source_dates=[date(2026, 7, 1)],
                acquisition_window_start=date(2026, 8, 1),
                acquisition_window_end=date(2026, 7, 15),
            )

        with self.assertRaisesRegex(ValueError, "source_dates precede"):
            ExternalReferenceInput(
                reference_id="REF-DATE-2",
                source_provider="PRODES",
                license_name="CC-BY-4.0",
                license_reference="https://terrabrasilis.dpi.inpe.br/",
                attribution="INPE PRODES",
                permitted_for_validation=True,
                source_dates=[date(2025, 1, 1)],
                acquisition_window_start=date(2026, 1, 1),
                acquisition_window_end=date(2026, 12, 1),
            )

        with self.assertRaisesRegex(ValueError, "archive_sha256"):
            ExternalReferenceInput(
                reference_id="REF-HASH",
                source_provider="PRODES",
                license_name="CC-BY-4.0",
                license_reference="https://terrabrasilis.dpi.inpe.br/",
                attribution="INPE PRODES",
                permitted_for_validation=True,
                source_dates=[date(2026, 7, 1)],
                archive_sha256="not-a-digest",
            )

        with self.assertRaisesRegex(ValueError, "inference of illegality"):
            ExternalReferenceInput(
                reference_id="REF-LEGAL",
                source_provider="PRODES",
                license_name="CC-BY-4.0",
                license_reference="https://terrabrasilis.dpi.inpe.br/",
                attribution="INPE PRODES",
                permitted_for_validation=True,
                source_dates=[date(2026, 7, 1)],
                limitations=["Confirms illegal logging occurred at site."],
            )


class BlindingAndAdjudicationTests(unittest.TestCase):
    def test_packet_strips_primary_outputs_and_enforces_distinct_blinded_reviewers(self) -> None:
        ref = _sample_reference()
        packet, mapping = build_blinded_review_packet(
            case_id="BR051",
            review_round="round-2026-12",
            site_region="para_santarem",
            stratum="seasonal_crop",
            source_dates=[date(2025, 7, 21), date(2023, 7, 12), date(2024, 7, 21)],
            references=[ref],
            case_payload={
                "primary_prediction": [[1, 0], [0, 0]],
                "primary_reviewer_verdict": "forest_loss",
                "model_scores": 0.74,
                "priority_rank": 1,
                "legal_conclusion": "omitted",
            },
            usable_coverage_fraction=0.94,
            rgb_fallback_preview_id="BR051-rgb-ab",
            salt="blind-salt-1",
        )
        self.assertEqual(packet.blinded_token, make_blinded_token("BR051", "round-2026-12", "blind-salt-1"))
        self.assertFalse(packet.primary_prediction_exposed)
        self.assertFalse(packet.primary_reviewer_verdict_exposed)
        self.assertFalse(packet.model_scores_exposed)
        self.assertFalse(packet.priority_rank_exposed)
        self.assertTrue(packet.rgb_fallback_available)
        self.assertEqual(packet.source_dates, [date(2023, 7, 12), date(2024, 7, 21), date(2025, 7, 21)])
        self.assertEqual(
            mapping.stripped_payload_keys,
            ("legal_conclusion", "model_scores", "primary_prediction", "primary_reviewer_verdict", "priority_rank"),
        )

        # Second review must be blinded and come from a distinct reviewer.
        with self.assertRaisesRegex(ValueError, "blinded_to_primary"):
            ReviewerInterpretation(
                blinded_token=packet.blinded_token,
                reviewer_id="rev-b",
                role="blinded_second",
                blinded_to_primary=False,
                interpretation_label="seasonal_crop",
                reviewed_at=_ts(13),
                source_dates_seen=packet.source_dates,
            )

        primary = ReviewerInterpretation(
            blinded_token=packet.blinded_token,
            reviewer_id="rev-a",
            role="primary",
            blinded_to_primary=False,
            interpretation_label="forest_loss",
            reviewed_at=_ts(12),
            source_dates_seen=packet.source_dates,
        )
        same_reviewer_second = ReviewerInterpretation(
            blinded_token=packet.blinded_token,
            reviewer_id="rev-a",
            role="blinded_second",
            blinded_to_primary=True,
            interpretation_label="seasonal_crop",
            reviewed_at=_ts(13),
            source_dates_seen=packet.source_dates,
        )
        with self.assertRaisesRegex(ValueError, "distinct"):
            BlindedReviewPair(
                case_id="BR051",
                blinded_token=packet.blinded_token,
                stratum="seasonal_crop",
                reference_ids=[ref.reference_id],
                primary=primary,
                second=same_reviewer_second,
            )

    def test_uncertain_and_low_cloud_guardrails_plus_adjudication_rules(self) -> None:
        ref = _sample_reference()
        tracker = AdjudicationTracker()
        tracker.register_reference(ref)
        token = make_blinded_token("XINGU-CLOUD", "r1")

        # Uncertain / low-visibility review without reason must fail.
        with self.assertRaisesRegex(ValueError, "uncertainty_reason"):
            ReviewerInterpretation(
                blinded_token=token,
                reviewer_id="rev-1",
                role="primary",
                blinded_to_primary=False,
                interpretation_label="uncertain",
                uncertain=True,
                visibility_ok=False,
                usable_coverage_fraction=0.42,
                reviewed_at=_ts(10),
                source_dates_seen=[date(2026, 9, 14), date(2026, 12, 8)],
            )

        pair = BlindedReviewPair(
            case_id="XINGU-CLOUD",
            blinded_token=token,
            stratum="low_cloud_visibility",
            reference_ids=[ref.reference_id],
            primary=ReviewerInterpretation(
                blinded_token=token,
                reviewer_id="rev-1",
                role="primary",
                blinded_to_primary=False,
                interpretation_label="low_cloud_visibility",
                confounder_tags=("low_cloud_visibility",),
                visibility_ok=False,
                usable_coverage_fraction=0.42,
                uncertain=True,
                uncertainty_reason="Follow-up scene obscured by dense cloud (<70% usable).",
                reviewed_at=_ts(10),
                source_dates_seen=[date(2026, 9, 14), date(2026, 12, 8)],
            ),
            second=ReviewerInterpretation(
                blinded_token=token,
                reviewer_id="rev-2",
                role="blinded_second",
                blinded_to_primary=True,
                interpretation_label="low_cloud_visibility",
                confounder_tags=("low_cloud_visibility", "shadow"),
                visibility_ok=False,
                usable_coverage_fraction=0.45,
                uncertain=True,
                uncertainty_reason="Cloud and shadow mask cover flagged footprint.",
                reviewed_at=_ts(11),
                source_dates_seen=[date(2026, 9, 14), date(2026, 12, 8)],
            ),
        )
        tracker.record_pair(pair)

        # Low-cloud visibility cases must not resolve as forest_loss or no_change.
        with self.assertRaisesRegex(ValueError, "Low-cloud visibility"):
            tracker.record_adjudication(
                AdjudicationRecord(
                    case_id="XINGU-CLOUD",
                    blinded_token=token,
                    adjudicator_id="adj-3",
                    final_label="forest_loss",
                    resolution_status="resolved_by_adjudication",
                    adjudication_reason="Overriding cloud hold prematurely.",
                    adjudicated_at=_ts(12),
                )
            )

        held = tracker.auto_adjudicate_agreed_or_hold(
            case_id="XINGU-CLOUD",
            adjudicated_at=_ts(12),
            missing_inputs=["cloud_free_c_scene"],
        )
        self.assertEqual(held.resolution_status, "held_low_cloud_visibility")
        self.assertEqual(held.final_label, "low_cloud_visibility")

    def test_four_strata_adjudication_cohens_kappa_and_small_clearing_148_audit(self) -> None:
        ref = _sample_reference(missing_inputs=["ground_plot_br051"])
        tracker = AdjudicationTracker()
        tracker.register_reference(ref)

        dates = [date(2025, 7, 15), date(2026, 7, 20)]

        def make_pair(
            case_id: str,
            stratum: str,
            p_label: str,
            s_label: str,
            *,
            visibility_ok: bool = True,
            cov: float = 0.95,
            uncertain: bool = False,
        ) -> BlindedReviewPair:
            pkt, _ = build_blinded_review_packet(
                case_id=case_id,
                review_round="r-2026",
                site_region="amazon_brazil",
                stratum=stratum,  # type: ignore[arg-type]
                source_dates=dates,
                references=[ref],
                usable_coverage_fraction=cov,
            )
            reason = "Low cloud cover or ambiguous canopy transition." if (uncertain or not visibility_ok) else None
            return BlindedReviewPair(
                case_id=case_id,
                blinded_token=pkt.blinded_token,
                stratum=stratum,  # type: ignore[arg-type]
                reference_ids=[ref.reference_id],
                primary=ReviewerInterpretation(
                    blinded_token=pkt.blinded_token,
                    reviewer_id="rev-primary",
                    role="primary",
                    blinded_to_primary=False,
                    interpretation_label=p_label,  # type: ignore[arg-type]
                    visibility_ok=visibility_ok,
                    usable_coverage_fraction=cov,
                    uncertain=uncertain,
                    uncertainty_reason=reason,
                    rgb_fallback_reviewed=True,
                    reviewed_at=_ts(10),
                    source_dates_seen=dates,
                ),
                second=ReviewerInterpretation(
                    blinded_token=pkt.blinded_token,
                    reviewer_id="rev-second",
                    role="blinded_second",
                    blinded_to_primary=True,
                    interpretation_label=s_label,  # type: ignore[arg-type]
                    visibility_ok=visibility_ok,
                    usable_coverage_fraction=cov,
                    uncertain=uncertain,
                    uncertainty_reason=reason,
                    rgb_fallback_reviewed=True,
                    reviewed_at=_ts(11),
                    source_dates_seen=dates,
                ),
            )

        # 1) seasonal_crop: disagreement (forest_loss vs seasonal_crop) resolved by adjudicator
        p_crop = make_pair("CASE-CROP", "seasonal_crop", "forest_loss", "seasonal_crop")
        tracker.record_pair(p_crop)
        with self.assertRaisesRegex(ValueError, "disagreement"):
            tracker.auto_adjudicate_agreed_or_hold(case_id="CASE-CROP", adjudicated_at=_ts(12))
        with self.assertRaisesRegex(ValueError, "Independent adjudicator_id"):
            tracker.record_adjudication(
                AdjudicationRecord(
                    case_id="CASE-CROP",
                    blinded_token=p_crop.blinded_token,
                    adjudicator_id="rev-primary",
                    final_label="seasonal_crop",
                    resolution_status="resolved_by_adjudication",
                    adjudication_reason="Self-adjudication should fail.",
                    adjudicated_at=_ts(12),
                )
            )
        tracker.record_adjudication(
            AdjudicationRecord(
                case_id="CASE-CROP",
                blinded_token=p_crop.blinded_token,
                adjudicator_id="adj-independent",
                final_label="seasonal_crop",
                resolution_status="resolved_by_adjudication",
                adjudication_reason="NICFI reference shows harvested crop rotation, not canopy clearing.",
                adjudicated_at=_ts(12),
            )
        )

        # 2) burn: agreement on fire_burn
        p_burn = make_pair("CASE-BURN", "burn", "fire_burn", "fire_burn")
        tracker.record_pair(p_burn)
        tracker.auto_adjudicate_agreed_or_hold(case_id="CASE-BURN", adjudicated_at=_ts(12))

        # 3) regrowth: agreement on secondary_regrowth
        p_reg = make_pair("CASE-REGROWTH", "regrowth", "secondary_regrowth", "secondary_regrowth")
        tracker.record_pair(p_reg)
        tracker.auto_adjudicate_agreed_or_hold(case_id="CASE-REGROWTH", adjudicated_at=_ts(12))

        # 4) low_cloud_visibility: held due to < 70% usable coverage
        p_cloud = make_pair(
            "CASE-CLOUD",
            "low_cloud_visibility",
            "low_cloud_visibility",
            "low_cloud_visibility",
            visibility_ok=False,
            cov=0.52,
            uncertain=True,
        )
        tracker.record_pair(p_cloud)
        tracker.auto_adjudicate_agreed_or_hold(case_id="CASE-CLOUD", adjudicated_at=_ts(12))

        # 5) confirmed_forest_loss: agreement on forest_loss with real small clearings (< 500 px)
        p_loss = make_pair("CASE-LOSS", "confirmed_forest_loss", "forest_loss", "forest_loss")
        tracker.record_pair(p_loss)
        tracker.auto_adjudicate_agreed_or_hold(case_id="CASE-LOSS", adjudicated_at=_ts(12))

        # Audit small clearings alongside #148:
        # - CASE-CROP: empty truth (crop confounder), model flagged 2 small false-positive patches,
        #   while mandatory RGB fallback flagged 0.
        empty_truth = np.zeros((32, 32), dtype=bool)
        crop_pred = np.zeros((32, 32), dtype=bool)
        crop_pred[2:6, 2:6] = True
        crop_pred[20:24, 20:24] = True
        before_rgb = [[[30, 120, 30] for _ in range(32)] for _ in range(32)]
        after_rgb = [[[35, 122, 32] for _ in range(32)] for _ in range(32)]
        rgb_res = compute_rgb_diff(before_rgb, after_rgb, decision_threshold=0.16)
        rgb_crop_mask = np.asarray(rgb_res.binary_mask, dtype=bool)

        crop_audit = tracker.audit_small_clearing(
            case_id="CASE-CROP",
            model_name="siamese_unet_v1",
            prediction_mask=crop_pred,
            reference_mask=empty_truth,
            rgb_fallback_mask=rgb_crop_mask,
        )
        self.assertEqual(crop_audit.confounder_unmatched_predictions, 2)
        self.assertIn("confounder_unmatched_prediction", crop_audit.audit_flags)
        self.assertIn("rgb_fallback_differs_on_small_clearings", crop_audit.audit_flags)

        # - CASE-LOSS: 2 small clearings (< 500 px), 1 detected and 1 missed by primary model.
        loss_truth = np.zeros((32, 32), dtype=bool)
        loss_truth[1:5, 1:5] = True  # 16 px small clearing #1
        loss_truth[24:28, 24:28] = True  # 16 px small clearing #2 (missed)
        loss_pred = np.zeros((32, 32), dtype=bool)
        loss_pred[1:5, 1:5] = True
        loss_audit = tracker.audit_small_clearing(
            case_id="CASE-LOSS",
            model_name="siamese_unet_v1",
            prediction_mask=loss_pred,
            reference_mask=loss_truth,
            rgb_fallback_mask=loss_truth,
        )
        self.assertEqual(loss_audit.primary_patch_counts.small_detected, 1)
        self.assertEqual(loss_audit.primary_patch_counts.small_missed, 1)
        self.assertAlmostEqual(loss_audit.small_clearing_recall or 0.0, 0.5)
        self.assertAlmostEqual(loss_audit.rgb_fallback_small_recall or 0.0, 1.0)
        self.assertIn("missed_small_clearing", loss_audit.audit_flags)

        summary = tracker.summarize_adjudication()
        self.assertTrue(summary["all_required_strata_covered"])
        self.assertEqual(summary["missing_required_strata"], [])
        self.assertEqual(summary["pooled"]["cases"], 5)
        self.assertEqual(summary["pooled"]["agreed_cases"], 4)
        self.assertEqual(summary["pooled"]["disagreement_cases"], 1)
        self.assertEqual(summary["pooled"]["held_low_cloud_cases"], 1)
        expected_kappa = compute_cohens_kappa(list(tracker.pairs.values()))
        self.assertEqual(summary["pooled"]["cohens_kappa"], expected_kappa)
        self.assertIsNotNone(expected_kappa)
        self.assertLess(expected_kappa, 1.0)

        sc_summary = tracker.summarize_small_clearings()
        self.assertEqual(sc_summary["audited_cases"], 2)
        self.assertEqual(sc_summary["pooled"]["small_detected"], 1)
        self.assertEqual(sc_summary["pooled"]["small_missed"], 1)
        self.assertEqual(sc_summary["pooled"]["confounder_unmatched_predictions"], 2)

        report_json = export_blinded_validation_report(tracker)
        parsed = json.loads(report_json)
        self.assertFalse(parsed["confidence_available"])
        self.assertEqual(parsed["score_type"], "raw_change_score")
        self.assertTrue(parsed["rgb_fallback_preserved"])
        self.assertFalse(parsed["inference_of_illegality"])
        self.assertTrue(parsed["private_data_excluded_from_git"])
        self.assertIn("ground_plot_br051", parsed["missing_inputs"])
        self.assertIn("clear_followup_imagery", parsed["missing_inputs"])

        md = render_blinded_validation_markdown(parsed)
        self.assertIn("seasonal_crop", md)
        self.assertIn("low_cloud_visibility", md)
        self.assertIn("Small-Clearing Audit (#148", md)

    def test_kappa_edge_cases_missing_strata_and_cli_bundle_validation(self) -> None:
        self.assertIsNone(compute_cohens_kappa([]))

        ref = _sample_reference("REF-CLI")
        pkt, _ = build_blinded_review_packet(
            case_id="BR012",
            review_round="r-cli",
            site_region="mato_grosso",
            stratum="burn",
            source_dates=[date(2025, 7, 15)],
            references=[ref],
        )
        pair = BlindedReviewPair(
            case_id="BR012",
            blinded_token=pkt.blinded_token,
            stratum="burn",
            reference_ids=[ref.reference_id],
            primary=ReviewerInterpretation(
                blinded_token=pkt.blinded_token,
                reviewer_id="r1",
                role="primary",
                blinded_to_primary=False,
                interpretation_label="fire_burn",
                reviewed_at=_ts(9),
                source_dates_seen=[date(2025, 7, 15)],
            ),
            second=ReviewerInterpretation(
                blinded_token=pkt.blinded_token,
                reviewer_id="r2",
                role="blinded_second",
                blinded_to_primary=True,
                interpretation_label="fire_burn",
                reviewed_at=_ts(10),
                source_dates_seen=[date(2025, 7, 15)],
            ),
        )
        # Single-class perfect agreement gives p_e == 1.0 -> None instead of ZeroDivisionError.
        self.assertIsNone(compute_cohens_kappa([pair]))

        tracker = AdjudicationTracker()
        tracker.register_reference(ref)
        tracker.record_pair(pair)
        tracker.auto_adjudicate_agreed_or_hold(case_id="BR012", adjudicated_at=_ts(11))
        summary = tracker.summarize_adjudication()
        self.assertFalse(summary["all_required_strata_covered"])
        self.assertEqual(
            summary["missing_required_strata"],
            ["seasonal_crop", "regrowth", "low_cloud_visibility"],
        )

        # CLI bundle verification round-trip.
        bundle = {
            "references": [ref.model_dump(mode="json")],
            "pairs": [pair.model_dump(mode="json")],
            "adjudications": [tracker.adjudications["BR012"].model_dump(mode="json")],
            "small_clearing_audits": [
                {
                    "case_id": "BR012",
                    "model_name": "rgb_diff_baseline",
                    "primary_patch_counts": {
                        "small_detected": 0,
                        "small_missed": 0,
                        "large_detected": 0,
                        "large_missed": 0,
                        "unmatched_predictions": 1,
                        "split_labels": 0,
                        "merged_predictions": 0,
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = root / "bundle.json"
            out_json = root / "report.json"
            out_md = root / "report.md"
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
            rc = blinded_cli_main(
                [str(bundle_path), "--output-json", str(out_json), "--output-markdown", str(out_md)]
            )
            self.assertEqual(rc, 0)
            out_payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(out_payload["small_clearing_audit"]["pooled"]["confounder_unmatched_predictions"], 1)
            self.assertIn("Blinded Forest-Specificity Validation Report", out_md.read_text(encoding="utf-8"))

    def test_numpy_patch_fallback_matches_scipy_148_patch_counts(self) -> None:
        cases = [
            (np.zeros((6, 6), dtype=bool), np.zeros((6, 6), dtype=bool), 0.25),
            (np.eye(6, dtype=bool), np.eye(6, dtype=bool), 0.25),
            (np.ones((1, 5), dtype=bool), np.array([[1, 1, 0, 1, 1]], dtype=bool), 0.25),
            (np.array([[1, 1, 0, 1, 1]], dtype=bool), np.ones((1, 5), dtype=bool), 0.25),
            (
                np.array([[1, 1, 0, 1, 1], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=bool),
                np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=bool),
                0.25,
            ),
            (
                np.array([[1, 1, 0, 1, 1], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=bool),
                np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=bool),
                0.26,
            ),
        ]
        if find_spec("scipy"):
            from ml.patch_recall import patch_counts

            for pred, truth, iou in cases:
                self.assertEqual(
                    _patch_counts_numpy(pred, truth, min_iou=iou),
                    patch_counts(pred, truth, min_iou=iou),
                )
        else:
            counts = _patch_counts_numpy(cases[4][0], cases[4][1], min_iou=0.25)
            self.assertEqual(counts["small_detected"], 2)


if __name__ == "__main__":
    unittest.main()
