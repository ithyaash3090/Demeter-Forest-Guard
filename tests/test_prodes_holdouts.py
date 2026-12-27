"""Unit tests for Issue #157 Brazil PRODES geographic holdouts, pipeline, and RGB fallback."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from ml.prodes_holdouts import (
    NO_LEGAL_INFERENCE_NOTICE,
    PRODES_MODEL_TRACK,
    ExternalProdesLabelsRequiredError,
    ProdesHoldoutError,
    ProdesSampleRecord,
    TemporalLeakageError,
    aggregate_prodes_regional_metrics,
    assign_spatial_regions,
    audit_brazil_catalogue_prodes_readiness,
    compute_prodes_eligible_masks,
    compute_prodes_metrics,
    filter_eligible_prodes_samples,
    split_prodes_regions,
    validate_sample_temporal_integrity,
    verify_geographic_holdout_integrity,
)
from ml.prodes_pipeline import (
    TORCH_AVAILABLE,
    ProdesPipelineConfig,
    load_external_prodes_dataset,
    make_synthetic_prodes_smoke_samples,
    sample_patches_within_split,
    select_threshold_validation_only,
    train_and_evaluate_prodes_pipeline,
)
from scripts import evaluate_prodes_holdouts

if TORCH_AVAILABLE:
    import torch

    from ml.prodes_pipeline import MaskedBCEDiceLoss


def _record(
    sample_id: str,
    region_id: str,
    *,
    a_date: str = "2023-07-15",
    b_date: str = "2024-07-15",
    feature_dates: dict[str, str] | None = None,
    cutoff: str = "2024-12-31",
    date_uncertain: bool = False,
    prodes_available: bool = True,
    source: str = "external_inpe_prodes",
    lat: float | None = None,
    lon: float | None = None,
    sha: str | None = None,
) -> ProdesSampleRecord:
    return ProdesSampleRecord(
        sample_id=sample_id,
        region_id=region_id,
        baseline_year=2023,
        target_year=2024,
        frame_a_date=a_date,
        frame_b_date=b_date,
        feature_dates=feature_dates or {"frame_a": a_date, "frame_b": b_date},
        target_cutoff_date=cutoff,
        date_uncertain=date_uncertain,
        prodes_label_available=prodes_available,
        prodes_label_source=source,  # type: ignore[arg-type]
        latitude=lat,
        longitude=lon,
        chip_sha256=sha,
    )


class ProdesHoldoutTests(unittest.TestCase):
    def test_temporal_exclusions_block_uncertain_dates_and_future_features(self) -> None:
        valid = _record("S_OK", "R1")
        uncertain = _record("S_UNC", "R1", date_uncertain=True)
        bad_order = _record("S_ORD", "R2", a_date="2024-08-01", b_date="2024-07-01")
        future_feat = _record(
            "S_FUT",
            "R3",
            feature_dates={"frame_a": "2023-07-15", "frame_b": "2024-07-15", "frame_c": "2025-07-21"},
            cutoff="2024-12-31",
        )

        self.assertEqual(validate_sample_temporal_integrity(valid, strict=True), (True, None, None))
        with self.assertRaises(TemporalLeakageError):
            validate_sample_temporal_integrity(future_feat, strict=True)
        with self.assertRaises(TemporalLeakageError):
            validate_sample_temporal_integrity(bad_order, strict=True)

        retained, audit = filter_eligible_prodes_samples(
            [valid, uncertain, bad_order, future_feat],
            require_external_labels=True,
        )
        self.assertEqual([r.sample_id for r in retained], ["S_OK"])
        self.assertEqual(audit.excluded_count, 3)
        self.assertEqual(
            audit.counts_by_reason,
            {"date_uncertain": 1, "future_feature": 1, "invalid_chronology": 1},
        )

    def test_baseline_forest_and_prior_loss_exclusions(self) -> None:
        tc = np.array([[85, 85, 20, 85], [85, 85, 85, 85]], dtype=np.uint8)
        ly = np.array([[0, 22, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)  # (0,1)=2022 prior
        scl = np.array([[4, 4, 4, 6], [4, 8, 4, 4]], dtype=np.uint8)  # (0,3)=water, (1,1)=cloud
        prodes_prior = np.array([[False, False, False, False], [True, False, False, False]])
        uncertain = np.array([[False, False, False, False], [False, False, True, False]])
        clearing = np.ones((2, 4), dtype=bool)

        eligible, target, summary = compute_prodes_eligible_masks(
            prodes_clearing_mask=clearing,
            treecover_pct=tc,
            hansen_lossyear=ly,
            scl=scl,
            prodes_prior_clearing=prodes_prior,
            uncertain_mask=uncertain,
            baseline_year=2023,
            case_id="BR051",
        )
        # Only (0,0) and (1,3) survive: (0,1) Hansen prior, (0,2) non-forest,
        # (0,3) water, (1,0) PRODES prior, (1,1) cloud, (1,2) uncertain mask.
        self.assertEqual(summary.eligible_forest_pixels, 2)
        self.assertEqual(summary.clearing_in_forest_pixels, 2)
        self.assertEqual(summary.clearing_outside_forest_ignored_pixels, 6)
        self.assertTrue(eligible[0, 0] and eligible[1, 3])
        self.assertFalse(target[0, 1] or target[0, 2] or target[1, 0] or target[1, 2])

    def test_regions_separated_before_sampling_and_buffer_enforced(self) -> None:
        records = [
            _record("A1", "R_A", lat=-3.0, lon=-52.0, sha="a" * 64),
            _record("A2", "R_A", lat=-3.01, lon=-52.01, sha="b" * 64),
            _record("B1", "R_B", lat=-6.0, lon=-55.0, sha="c" * 64),
            _record("C1", "R_C", lat=-9.5, lon=-64.0, sha="d" * 64),
        ]
        manifest = split_prodes_regions(
            records,
            seed=42,
            min_buffer_km=50.0,
            explicit_splits={"R_A": "train", "R_B": "val", "R_C": "test"},
        )
        self.assertTrue(manifest.isolated_from_forest_change_v1)
        self.assertTrue(manifest.isolated_from_v2_143_148)
        self.assertTrue(manifest.regions_separated_before_sampling)
        self.assertGreater(manifest.min_cross_split_km or 0.0, 300.0)
        verify_geographic_holdout_integrity(manifest)

        # Too-strict spatial buffer raises ProdesHoldoutError.
        with self.assertRaises(ProdesHoldoutError):
            split_prodes_regions(
                records,
                min_buffer_km=2000.0,
                explicit_splits={"R_A": "train", "R_B": "val", "R_C": "test"},
            )

        # Region leakage caught by integrity verifier.
        bad_manifest = manifest.model_copy(
            update={"regions": {**manifest.regions, "val": ["R_A", "R_B"]}}
        )
        with self.assertRaises(ProdesHoldoutError):
            verify_geographic_holdout_integrity(bad_manifest)

    def test_assign_spatial_regions_and_102_site_catalogue_audit(self) -> None:
        raw = [
            ProdesSampleRecord(
                sample_id="X1",
                region_id="X1",
                baseline_year=2023,
                target_year=2024,
                frame_a_date="2023-07-12",
                frame_b_date="2024-07-21",
                stac_id_a="S2B_T20LLQ_20230712T143817_L2A",
            ),
            ProdesSampleRecord(
                sample_id="X2",
                region_id="X2",
                baseline_year=2023,
                target_year=2024,
                frame_a_date="2023-07-12",
                frame_b_date="2024-07-21",
                latitude=-9.55,
                longitude=-64.05,
            ),
        ]
        assigned = assign_spatial_regions(raw)
        self.assertEqual(assigned[0].region_id, "20LLQ")
        self.assertTrue(assigned[1].region_id.startswith("GEO_"))

        audit = audit_brazil_catalogue_prodes_readiness()
        self.assertEqual(audit["model_track"], PRODES_MODEL_TRACK)
        self.assertTrue(audit["isolated_from_forest_change_v1"])
        self.assertTrue(audit["isolated_from_v2_143_148"])
        self.assertEqual(audit["total_indexed_sites"], 102)
        self.assertEqual(audit["total_regions"], 12)
        self.assertFalse(audit["external_prodes_labels_present"])
        self.assertFalse(audit["ready_for_real_prodes_training"])

    def test_external_prodes_labels_required_for_real_training(self) -> None:
        unlabeled = [
            _record("S1", "R1", prodes_available=False, source="unavailable"),
            _record("S2", "R2", prodes_available=False, source="unavailable"),
            _record("S3", "R3", prodes_available=False, source="unavailable"),
        ]
        with self.assertRaises(ExternalProdesLabelsRequiredError):
            split_prodes_regions(unlabeled, require_external_labels=True)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ExternalProdesLabelsRequiredError):
                load_external_prodes_dataset(Path(tmp) / "missing.json")

    def test_area_bias_metrics_and_unknown_pixel_scale(self) -> None:
        valid = np.array([[True, True, True, False], [True, True, True, False]])
        target = np.array([[True, True, False, True], [False, False, False, True]])
        # Pred predicts 3 pixels inside valid (2 TP, 1 FP) vs 2 reference pixels -> +1 px (+50% bias)
        pred = np.array([[True, True, True, True], [False, False, False, True]])

        m = compute_prodes_metrics(pred, target, valid, pixel_size_m=10.0)
        self.assertEqual((m.tp, m.fp, m.tn, m.fn), (2, 1, 3, 0))
        self.assertEqual(m.valid_pixels, 6)
        self.assertEqual(m.excluded_pixels, 2)
        self.assertAlmostEqual(m.precision, 2 / 3, places=5)
        self.assertAlmostEqual(m.recall, 1.0, places=5)
        self.assertAlmostEqual(m.iou, 2 / 3, places=5)
        self.assertEqual(m.area_bias_pixels, 1)
        self.assertAlmostEqual(m.relative_area_bias or 0.0, 0.5, places=6)
        self.assertAlmostEqual(m.area_ratio or 0.0, 1.5, places=6)
        self.assertAlmostEqual(m.predicted_area_ha or 0.0, 0.03, places=4)
        self.assertAlmostEqual(m.reference_area_ha or 0.0, 0.02, places=4)
        self.assertAlmostEqual(m.area_bias_ha or 0.0, 0.01, places=4)

        no_scale = compute_prodes_metrics(pred, target, valid, pixel_size_m=None)
        self.assertIsNone(no_scale.predicted_area_ha)
        self.assertIsNone(no_scale.reference_area_ha)
        self.assertIsNone(no_scale.area_bias_ha)

        reg = aggregate_prodes_regional_metrics(
            [("R1", 2, 1, 3, 0, 2), ("R2", 1, 0, 4, 1, 0)],
            split="test",
            pixel_size_m=10.0,
        )
        self.assertEqual(reg.region_count, 2)
        self.assertEqual(reg.pooled.area_bias_pixels, 0)
        self.assertAlmostEqual(reg.pooled.relative_area_bias or 0.0, 0.0, places=6)

    def test_validation_only_threshold_and_patch_split_guard(self) -> None:
        scores = [np.array([[0.1, 0.8], [0.2, 0.9]], dtype=np.float32)]
        targets = [np.array([[False, True], [False, True]])]
        valid = [np.ones((2, 2), dtype=bool)]
        with self.assertRaises(ProdesHoldoutError):
            select_threshold_validation_only(scores, targets, valid, split="test")
        thr, stats = select_threshold_validation_only(scores, targets, valid, split="val")
        self.assertGreaterEqual(thr, 0.21)
        self.assertLessEqual(thr, 0.8)
        self.assertEqual(stats["f1"], 1.0)
        self.assertEqual(stats["relative_area_bias"], 0.0)

        synth = make_synthetic_prodes_smoke_samples(num_regions=3, samples_per_region=1, size=32)
        manifest = split_prodes_regions(
            [s.record for s in synth],
            require_external_labels=True,
            allow_synthetic_fixture=True,
        )
        # Attempting to sample a val item under train split must fail.
        val_id = manifest.samples["val"][0].sample_id
        val_item = next(s for s in synth if s.record.sample_id == val_id)
        with self.assertRaises(ProdesHoldoutError):
            sample_patches_within_split(
                [val_item], manifest, "train", patch_size=16, patches_per_sample=1, seed=42
            )

    def test_rgb_fallback_pipeline_and_no_legal_inference(self) -> None:
        samples = make_synthetic_prodes_smoke_samples(num_regions=4, samples_per_region=1, size=32)
        # Synthetic fixtures are blocked unless allow_synthetic_fixture=True.
        with self.assertRaises(ExternalProdesLabelsRequiredError):
            train_and_evaluate_prodes_pipeline(
                samples, require_external_labels=True, allow_synthetic_fixture=False
            )

        cfg = ProdesPipelineConfig(patch_size=16, patches_per_sample=2, epochs=2, seed=7)
        report = train_and_evaluate_prodes_pipeline(
            samples,
            config=cfg,
            require_external_labels=True,
            allow_synthetic_fixture=True,
            use_rgb_fallback=True,
        )
        self.assertTrue(report.separate_from_v1)
        self.assertTrue(report.separate_from_v2_143_148)
        self.assertTrue(report.fallback_used)
        self.assertEqual(report.score_type, "raw_change_score")
        self.assertFalse(report.confidence_available)
        self.assertTrue(report.contains_synthetic_fixtures)
        self.assertFalse(report.external_prodes_labels_used)
        self.assertEqual(report.no_legal_inference_notice, NO_LEGAL_INFERENCE_NOTICE)
        self.assertEqual(report.detector_metrics.pooled, report.visual_baseline_metrics.pooled)
        self.assertGreater(report.detector_metrics.pooled.f1, 0.5)

    @unittest.skipUnless(TORCH_AVAILABLE, "requires PyTorch")
    def test_masked_loss_and_pytorch_external_disk_roundtrip(self) -> None:
        loss_fn = MaskedBCEDiceLoss()
        logits = torch.zeros((1, 1, 4, 4), requires_grad=True)
        targets = torch.ones((1, 1, 4, 4))
        valid_mask = torch.zeros((1, 1, 4, 4))
        valid_mask[:, :, :2, :2] = 1.0
        loss = loss_fn(logits, targets, valid_mask)
        loss.backward()
        assert logits.grad is not None
        # Excluded pixels must receive zero BCE+Dice gradient.
        self.assertTrue((logits.grad[:, :, 2:, :] == 0).all())
        self.assertTrue((logits.grad[:, :, :, 2:] == 0).all())
        self.assertTrue((logits.grad[:, :, :2, :2] != 0).any())

        # End-to-end external manifest load + PyTorch train/eval + checkpoint SHA provenance.
        smoke = make_synthetic_prodes_smoke_samples(num_regions=4, samples_per_region=1, size=32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_samples = []
            for idx, item in enumerate(smoke):
                prefix = f"sample_{idx}"
                Image.fromarray(item.before_rgb).save(root / f"{prefix}_a.png")
                Image.fromarray(item.after_rgb).save(root / f"{prefix}_b.png")
                Image.fromarray((item.eligible_mask.astype(np.uint8) * 255)).save(
                    root / f"{prefix}_forest.png"
                )
                Image.fromarray((item.target_clearing_mask.astype(np.uint8) * 255)).save(
                    root / f"{prefix}_prodes.png"
                )
                rec = item.record.model_copy(
                    update={
                        "prodes_label_source": "external_inpe_prodes",
                        "before_rgb_path": f"{prefix}_a.png",
                        "after_rgb_path": f"{prefix}_b.png",
                        "baseline_forest_path": f"{prefix}_forest.png",
                        "prodes_label_path": f"{prefix}_prodes.png",
                    }
                )
                manifest_samples.append(rec.model_dump())

            manifest_path = root / "prodes_manifest.json"
            manifest_path.write_text(
                json.dumps({"samples": manifest_samples}), encoding="utf-8"
            )
            loaded = load_external_prodes_dataset(manifest_path)
            self.assertEqual(len(loaded), 4)

            ckpt = root / "prodes_ckpt.pt"
            cfg = ProdesPipelineConfig(
                patch_size=16, patches_per_sample=2, epochs=2, batch_size=2, seed=42
            )
            report = train_and_evaluate_prodes_pipeline(
                loaded,
                config=cfg,
                require_external_labels=True,
                allow_synthetic_fixture=False,
                checkpoint_out=ckpt,
            )
            self.assertTrue(ckpt.is_file())
            self.assertTrue(report.external_prodes_labels_used)
            self.assertFalse(report.contains_synthetic_fixtures)
            self.assertFalse(report.fallback_used)
            self.assertIsNotNone(report.provenance.checkpoint_sha256)
            self.assertEqual(report.threshold_selected_on, "validation_only")
            self.assertEqual(len(report.training_history), 2)
            self.assertIn("iou_delta", report.delta_vs_visual_baseline)

    def test_cli_audit_and_missing_labels_exit_code(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = evaluate_prodes_holdouts.main(["audit-catalogue"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["total_indexed_sites"], 102)
        self.assertFalse(payload["external_prodes_labels_present"])

        rc_missing = evaluate_prodes_holdouts.main(["train-eval"])
        self.assertEqual(rc_missing, 2)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_smoke = evaluate_prodes_holdouts.main(
                ["train-eval", "--allow-synthetic-smoke", "--rgb-fallback"]
            )
        self.assertEqual(rc_smoke, 0)
        report = json.loads(buf2.getvalue())
        self.assertTrue(report["fallback_used"])
        self.assertTrue(report["contains_synthetic_fixtures"])


if __name__ == "__main__":
    unittest.main()
