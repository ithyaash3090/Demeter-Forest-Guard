"""Unit and integration tests for Phase 3 Task 4 held-out test split evaluation."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image
from pydantic import ValidationError

from ml.calibration import (
    apply_calibration,
    compute_calibration_metrics,
    fit_probability_calibration,
)
from ml.confidence import CALIBRATED_CONFIDENCE_LABEL, CHANGE_SCORE_ONLY_LABEL
from ml.config import default_ml_config
from ml.dataset_loader import SplitIsolationError, load_forest_change_manifest
from ml.evaluation import (
    NUMPY_AVAILABLE,
    HeldOutComparisonReport,
    ModelEvaluationReport,
    _apply_calibration_fast,
    _compute_calibration_metrics_fast,
    _rgb_diff_pair_scores,
    compare_models_on_held_out_scores,
    evaluate_forest_change_benchmark,
    evaluate_scores_on_held_out_split,
    main as evaluation_cli_main,
)
from ml.provenance import verify_output_provenance
from ml.rgb_diff import compute_rgb_diff
from ml.siamese_unet import TORCH_AVAILABLE, TORCHVISION_AVAILABLE, TrainingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_ZIP_PATH = REPO_ROOT / "datasets" / "Forest-Change" / "Forest-Change-dataset.zip"


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _make_validation_and_test_scores() -> tuple[
    list[float], list[int], list[float], list[int]
]:
    """Generate deterministic miscalibrated val/test pairs with true change separation."""
    val_scores: list[float] = []
    val_targets: list[int] = []
    for idx in range(120):
        x = -2.0 + (4.0 * idx / 119.0)
        raw_prob = _sigmoid(2.6 * x + 0.5)
        true_prob = _sigmoid(1.5 * x - 0.6)
        label = 1 if (idx % 10) / 10.0 < true_prob else 0
        val_scores.append(round(raw_prob, 6))
        val_targets.append(label)

    test_scores: list[float] = []
    test_targets: list[int] = []
    for idx in range(100):
        x = -2.0 + (4.0 * idx / 99.0)
        raw_prob = _sigmoid(2.6 * x + 0.5)
        true_prob = _sigmoid(1.5 * x - 0.6)
        label = 1 if ((idx + 3) % 10) / 10.0 < true_prob else 0
        test_scores.append(round(raw_prob, 6))
        test_targets.append(label)
    return val_scores, val_targets, test_scores, test_targets


def _png_bytes(width: int, height: int, rgb: tuple[int, int, int], *, patch_rgb: tuple[int, int, int] | None = None) -> bytes:
    img = Image.new("RGB", (width, height), rgb)
    if patch_rgb is not None:
        for y in range(height // 2):
            for x in range(width // 2):
                img.putpixel((x, y), patch_rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _label_png_bytes(width: int, height: int, *, change_quadrant: bool) -> bytes:
    img = Image.new("L", (width, height), 0)
    if change_quadrant:
        for y in range(height // 2):
            for x in range(width // 2):
                img.putpixel((x, y), 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_synthetic_forest_change_zip(
    zip_path: Path,
    *,
    width: int = 32,
    height: int = 32,
    leak_across_splits: bool = False,
) -> None:
    """Create a synthetic (train=4, val=2, test=2) zip with distinct linked groups."""
    pairs = {
        "train": [
            ("tr_1", (10, 80, 20), (220, 220, 220), True),
            ("tr_2", (15, 90, 25), (15, 90, 25), False),
            ("tr_3", (20, 85, 30), (210, 210, 210), True),
            ("tr_4", (25, 95, 35), (30, 95, 40), False),
        ],
        "val": [
            ("va_1", (12, 82, 22), (235, 235, 235), True),
            ("va_2", (18, 88, 28), (24, 92, 32), False),
        ],
        "test": [
            ("te_1", (14, 84, 24), (240, 240, 240), True),
            ("te_2", (22, 92, 32), (26, 94, 34), False),
        ],
    }
    shared_a = _png_bytes(width, height, (50, 100, 50))
    with zipfile.ZipFile(zip_path, "w") as archive:
        for split, items in pairs.items():
            for stem, base_rgb, diff_rgb, has_change in items:
                if leak_across_splits and stem in ("tr_1", "te_1"):
                    data_a = shared_a
                else:
                    data_a = _png_bytes(width, height, base_rgb)
                data_b = _png_bytes(
                    width,
                    height,
                    base_rgb,
                    patch_rgb=diff_rgb if has_change else None,
                )
                data_l = _label_png_bytes(width, height, change_quadrant=has_change)
                archive.writestr(f"Forest-Change-dataset/images/{split}/A/{stem}.png", data_a)
                archive.writestr(f"Forest-Change-dataset/images/{split}/B/{stem}.png", data_b)
                archive.writestr(f"Forest-Change-dataset/images/{split}/label/{stem}.png", data_l)


class HeldOutEvaluationCoreTests(unittest.TestCase):
    def test_reports_all_five_held_out_metrics_with_calibrated_validation_fit(self) -> None:
        val_s, val_t, test_s, test_t = _make_validation_and_test_scores()
        report = evaluate_scores_on_held_out_split(
            model_name="siamese_unet_resnet34",
            encoder="resnet34",
            val_scores=val_s,
            val_targets=val_t,
            test_scores=test_s,
            test_targets=test_t,
            test_pair_count=10,
            calibration_method="platt",
            threshold_objective="f1",
        )
        self.assertEqual(report.evaluation_split, "test")
        self.assertEqual(report.test_pair_count, 10)
        self.assertEqual(report.valid_pixel_count, len(test_s))
        self.assertTrue(report.confidence_available)
        self.assertEqual(report.score_type, "calibrated_probability")
        self.assertEqual(report.display_mode, "change_score_and_confidence")
        self.assertEqual(report.display_label, CALIBRATED_CONFIDENCE_LABEL)
        self.assertEqual(report.threshold_selected_on, "validation_only")
        self.assertEqual(report.calibration_fitted_on, "validation_only")
        self.assertIsNotNone(report.mean_calibrated_confidence)
        self.assertIsNotNone(report.test_raw_calibration_metrics)
        self.assertIsNotNone(report.test_calibrated_calibration_metrics)

        m = report.metrics
        self.assertEqual(m.tp + m.fp + m.tn + m.fn, len(test_s))
        self.assertGreater(m.iou, 0.4)
        self.assertGreater(m.precision, 0.5)
        self.assertGreater(m.recall, 0.5)
        self.assertGreater(m.f1, 0.5)
        self.assertGreaterEqual(m.false_positive_rate, 0.0)
        self.assertLessEqual(m.false_positive_rate, 1.0)
        self.assertEqual(verify_output_provenance(report.model_dump()), report.provenance)
        self.assertIn("Brazilian Sentinel-2", report.scope_limitation)

    def test_uncalibrated_fallback_displays_change_score_only(self) -> None:
        # Inverted scores force calibration fallback -> raw change score only
        val_s = [0.1 + 0.8 * i / 39.0 for i in range(40)]
        val_t = [1 if i < 20 else 0 for i in range(40)]
        test_s = [0.2, 0.4, 0.7, 0.9]
        test_t = [0, 0, 1, 1]

        report = evaluate_scores_on_held_out_split(
            model_name="rgb_diff_baseline",
            val_scores=val_s,
            val_targets=val_t,
            test_scores=test_s,
            test_targets=test_t,
            calibration_method="platt",
        )
        self.assertFalse(report.confidence_available)
        self.assertTrue(report.calibration_fallback_used)
        self.assertEqual(report.score_type, "raw_change_score")
        self.assertEqual(report.display_mode, "change_score_only")
        self.assertEqual(report.display_label, CHANGE_SCORE_ONLY_LABEL)
        self.assertIsNone(report.mean_calibrated_confidence)
        self.assertIsNone(report.test_calibrated_calibration_metrics)
        self.assertFalse(report.confidence_payload.confidence_available)
        self.assertEqual(verify_output_provenance(report.model_dump()), report.provenance)

        # Heuristic mode (skip validation fitting) also enforces raw change score only
        heuristic = evaluate_scores_on_held_out_split(
            model_name="rgb_diff_baseline",
            test_scores=test_s,
            test_targets=test_t,
            use_validation_threshold=False,
            fixed_threshold=0.5,
        )
        self.assertFalse(heuristic.confidence_available)
        self.assertEqual(heuristic.threshold_selected_on, "baseline_heuristic")
        self.assertEqual(heuristic.metrics.tp, 2)
        self.assertEqual(heuristic.metrics.tn, 2)
        self.assertEqual(heuristic.metrics.iou, 1.0)
        self.assertEqual(heuristic.metrics.f1, 1.0)
        self.assertEqual(heuristic.metrics.false_positive_rate, 0.0)

    def test_blocks_unpermitted_dataset_and_rejects_inconsistent_report(self) -> None:
        val_s, val_t, test_s, test_t = _make_validation_and_test_scores()
        with self.assertRaises(PermissionError):
            evaluate_scores_on_held_out_split(
                model_name="rgb_diff_baseline",
                val_scores=val_s,
                val_targets=val_t,
                test_scores=test_s,
                test_targets=test_t,
                dataset_id="JL1-CD-Trees",
            )
        with self.assertRaises(PermissionError):
            evaluate_scores_on_held_out_split(
                model_name="rgb_diff_baseline",
                val_scores=val_s,
                val_targets=val_t,
                test_scores=test_s,
                test_targets=test_t,
                dataset_id="Nonexistent-Dataset",
            )

        base = evaluate_scores_on_held_out_split(
            model_name="rgb_diff_baseline",
            test_scores=[0.1, 0.9],
            test_targets=[0, 1],
            use_validation_threshold=False,
        )
        bad_dict = base.model_dump()
        bad_dict["valid_pixel_count"] = 99
        with self.assertRaises(ValidationError):
            ModelEvaluationReport.model_validate(bad_dict)

    @unittest.skipUnless(NUMPY_AVAILABLE, "NumPy required for fast-path parity test")
    def test_numpy_fast_paths_match_pure_python_calibration_and_rgb_diff(self) -> None:
        import numpy as np

        val_s, val_t, test_s, test_t = _make_validation_and_test_scores()
        for method in ("platt", "temperature", "isotonic"):
            cal = fit_probability_calibration(val_s, val_t, method=method)  # type: ignore[arg-type]
            py_applied = apply_calibration(test_s, cal)
            np_applied = _apply_calibration_fast(np.asarray(test_s, dtype=np.float64), cal)
            for a, b in zip(py_applied, np_applied.tolist()):
                self.assertAlmostEqual(a, b, places=5)

        py_metrics = compute_calibration_metrics(test_s, test_t, n_bins=10)
        np_metrics = _compute_calibration_metrics_fast(
            np.asarray(test_s, dtype=np.float64),
            np.asarray(test_t, dtype=np.int64),
            n_bins=10,
        )
        self.assertEqual(py_metrics.brier_score, np_metrics.brier_score)
        self.assertEqual(py_metrics.log_loss, np_metrics.log_loss)
        self.assertEqual(py_metrics.ece, np_metrics.ece)

        # Verify vectorized RGB diff matches ml.rgb_diff.compute_rgb_diff
        before_grid = [[[10, 80, 20], [50, 100, 30]], [[200, 150, 100], [0, 0, 0]]]
        after_grid = [[[220, 200, 180], [50, 100, 30]], [[20, 40, 60], [255, 255, 255]]]
        ref = compute_rgb_diff(before_grid, after_grid)
        ref_flat = [val for row in ref.score_map for val in row]
        fast_flat = _rgb_diff_pair_scores(
            np.asarray(before_grid, dtype=np.float32),
            np.asarray(after_grid, dtype=np.float32),
        ).tolist()
        for r, f in zip(ref_flat, fast_flat):
            self.assertAlmostEqual(r, f, places=5)

    def test_compare_models_markdown_table_and_json_roundtrip(self) -> None:
        val_s, val_t, test_s, test_t = _make_validation_and_test_scores()
        siamese_val_s = [min(1.0, max(0.0, s + (0.15 if t == 1 else -0.15))) for s, t in zip(val_s, val_t)]
        siamese_test_s = [min(1.0, max(0.0, s + (0.15 if t == 1 else -0.15))) for s, t in zip(test_s, test_t)]

        comparison = compare_models_on_held_out_scores(
            rgb_val_scores=val_s,
            rgb_val_targets=val_t,
            rgb_test_scores=test_s,
            rgb_test_targets=test_t,
            siamese_val_scores=siamese_val_s,
            siamese_val_targets=val_t,
            siamese_test_scores=siamese_test_s,
            siamese_test_targets=test_t,
            linked_groups=25,
            test_pair_count=53,
        )
        self.assertTrue(comparison.siamese_available)
        self.assertIsNotNone(comparison.comparison_summary)
        assert comparison.comparison_summary is not None
        self.assertGreater(comparison.comparison_summary["iou_delta"], 0.0)
        self.assertGreater(comparison.comparison_summary["f1_delta"], 0.0)

        rows = comparison.to_metrics_table()
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["model_name"] for r in rows}, {"rgb_diff_baseline", "siamese_unet_resnet34"})
        md = comparison.to_markdown()
        self.assertIn("Held-Out Test Split Report", md)
        self.assertIn("siamese_unet_resnet34", md)
        self.assertIn("rgb_diff_baseline", md)
        self.assertIn("IoU", md)
        self.assertIn("FPR", md)

        restored = HeldOutComparisonReport.model_validate_json(comparison.model_dump_json())
        self.assertEqual(restored, comparison)

    def test_synthetic_zip_rgb_fallback_when_torch_unavailable_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            zip_path = tmp / "fc_synth.zip"
            json_out = tmp / "report.json"
            _write_synthetic_forest_change_zip(zip_path, leak_across_splits=False)

            manifest = load_forest_change_manifest(
                zip_path,
                expected_counts=(4, 2, 2),
                expected_groups=None,
            )
            with mock.patch("ml.evaluation.TORCH_AVAILABLE", False):
                report = evaluate_forest_change_benchmark(
                    manifest=manifest,
                    expected_counts=(4, 2, 2),
                    expected_groups=None,
                    include_siamese=True,
                )

            self.assertFalse(report.siamese_available)
            self.assertIsNone(report.siamese_unet)
            self.assertIn("PyTorch unavailable", report.siamese_unavailable_reason or "")
            self.assertEqual(report.split_counts, {"train": 4, "val": 2, "test": 2})
            self.assertEqual(report.rgb_diff_baseline.test_pair_count, 2)
            self.assertGreater(report.rgb_diff_baseline.metrics.iou, 0.9)
            self.assertEqual(report.rgb_diff_baseline.metrics.false_positive_rate, 0.0)

            # Verify CLI entrypoint writes JSON report cleanly
            manifest_args = [
                "--dataset",
                str(zip_path),
                "--json-out",
                str(json_out),
                "--calibration-method",
                "none",
            ]
            # CLI defaults to FOREST_CHANGE_SPLIT_COUNTS=(232,49,53), so synthetic 8-pair zip errors cleanly
            with self.assertRaises(SplitIsolationError):
                evaluation_cli_main(manifest_args)

            # Verify CLI writes JSON output cleanly when evaluate_forest_change_benchmark succeeds
            with mock.patch(
                "ml.evaluation.evaluate_forest_change_benchmark",
                return_value=report,
            ):
                exit_code = evaluation_cli_main(manifest_args)
            self.assertEqual(exit_code, 0)
            self.assertTrue(json_out.is_file())
            written = HeldOutComparisonReport.model_validate_json(
                json_out.read_text(encoding="utf-8")
            )
            self.assertEqual(written, report)

    def test_rejects_leaking_manifest_before_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc_leak.zip"
            _write_synthetic_forest_change_zip(zip_path, leak_across_splits=True)
            leaking_manifest = load_forest_change_manifest(
                zip_path,
                expected_counts=(4, 2, 2),
                expected_groups=None,
                check_image_hashes=False,
            )
            with self.assertRaises(SplitIsolationError):
                evaluate_forest_change_benchmark(
                    manifest=leaking_manifest,
                    expected_counts=(4, 2, 2),
                    expected_groups=None,
                )


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "PyTorch and torchvision are required for Siamese U-Net held-out evaluation tests",
)
class HeldOutEvaluationTorchTests(unittest.TestCase):
    def test_trains_and_evaluates_siamese_and_rgb_on_synthetic_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            zip_path = tmp / "fc_torch.zip"
            ckpt_path = tmp / "siamese_p3t4.pt"
            _write_synthetic_forest_change_zip(zip_path, width=32, height=32)

            manifest = load_forest_change_manifest(
                zip_path,
                expected_counts=(4, 2, 2),
                expected_groups=None,
            )
            report = evaluate_forest_change_benchmark(
                manifest=manifest,
                expected_counts=(4, 2, 2),
                expected_groups=None,
                include_siamese=True,
                checkpoint_path=ckpt_path,
                train_siamese_if_missing=True,
                train_config=TrainingConfig(
                    epochs=1,
                    learning_rate=1e-3,
                    device="cpu",
                    pretrained_encoder=False,
                ),
                batch_size=2,
                calibration_method="temperature",
            )
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(report.siamese_available)
            self.assertIsNotNone(report.siamese_unet)
            assert report.siamese_unet is not None
            self.assertEqual(report.siamese_unet.model_name, "siamese_unet_resnet34")
            self.assertEqual(report.siamese_unet.test_pair_count, 2)
            self.assertEqual(report.siamese_unet.provenance.checkpoint_ref, "siamese_p3t4.pt")
            self.assertIsNotNone(report.siamese_unet.provenance.checkpoint_sha256)
            self.assertEqual(
                verify_output_provenance(report.siamese_unet.model_dump()),
                report.siamese_unet.provenance,
            )
            self.assertIsNotNone(report.comparison_summary)


@unittest.skipUnless(
    REAL_ZIP_PATH.exists(),
    "Local Forest-Change archive not present",
)
class RealForestChangeHeldOutTests(unittest.TestCase):
    def test_real_forest_change_group_isolated_rgb_baseline_evaluation(self) -> None:
        cfg = default_ml_config()
        report = evaluate_forest_change_benchmark(
            REAL_ZIP_PATH,
            ml_config=cfg,
            include_siamese=False,
            calibration_method="platt",
            threshold_objective="f1",
        )
        self.assertEqual(report.dataset_id, "Forest-Change")
        self.assertEqual(report.split_counts, {"train": 232, "val": 49, "test": 53})
        self.assertEqual(report.linked_groups, 25)
        self.assertTrue(report.zero_split_leakage_verified)
        self.assertEqual(report.rgb_diff_baseline.test_pair_count, 53)
        self.assertEqual(report.rgb_diff_baseline.valid_pixel_count, 53 * 480 * 480)
        m = report.rgb_diff_baseline.metrics
        self.assertGreaterEqual(m.iou, 0.0)
        self.assertGreaterEqual(m.precision, 0.0)
        self.assertGreaterEqual(m.recall, 0.0)
        self.assertGreaterEqual(m.f1, 0.0)
        self.assertGreaterEqual(m.false_positive_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
