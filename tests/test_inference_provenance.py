"""Unit tests for Phase 3 Task 3 inference provenance tags."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from ml.change_map_contract import ChangeMapContract, build_default_uncalibrated_contract
from ml.compare_change_maps import compare_change_maps, compute_siamese_change_map
from ml.config import ThresholdAndCalibrationConfig, default_ml_config
from ml.provenance import (
    MODEL_VERSIONS,
    PROVENANCE_SCHEMA_VERSION,
    CalibrationProvenance,
    InferenceProvenance,
    ThresholdProvenance,
    attach_provenance_to_output,
    build_inference_provenance,
    build_provenance_from_config,
    compute_file_sha256,
    verify_output_provenance,
)
from ml.rgb_diff import compute_rgb_diff
from ml.siamese_unet import (
    TORCH_AVAILABLE,
    TORCHVISION_AVAILABLE,
    TrainingConfig,
    run_training_pipeline,
)

if TORCH_AVAILABLE:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from ml.siamese_unet import SiameseUNetResNet34


def _make_rgb(width: int, height: int, color: tuple[int, int, int]) -> list[list[list[int]]]:
    return [[list(color) for _ in range(width)] for _ in range(height)]


class InferenceProvenanceTests(unittest.TestCase):
    def test_deterministic_provenance_id_and_sensitivity(self) -> None:
        base = build_inference_provenance(
            model_name="rgb_diff_baseline",
            decision_threshold=0.5,
            evidence_version=1,
        )
        identical = build_inference_provenance(
            model_name="rgb_diff_baseline",
            decision_threshold=0.5,
            evidence_version=1,
        )
        different_threshold = build_inference_provenance(
            model_name="rgb_diff_baseline",
            decision_threshold=0.35,
            evidence_version=1,
        )
        different_version = build_inference_provenance(
            model_name="rgb_diff_baseline",
            model_version="rgb-diff-1.1.0",
            decision_threshold=0.5,
            evidence_version=1,
        )
        different_evidence = build_inference_provenance(
            model_name="rgb_diff_baseline",
            decision_threshold=0.5,
            evidence_version=2,
        )

        self.assertEqual(base.schema_version, PROVENANCE_SCHEMA_VERSION)
        self.assertEqual(base.model_version, MODEL_VERSIONS["rgb_diff_baseline"])
        self.assertEqual(base.provenance_id, identical.provenance_id)
        self.assertRegex(base.provenance_id, r"^prov-[0-9a-f]{16}$")
        self.assertNotEqual(base.provenance_id, different_threshold.provenance_id)
        self.assertNotEqual(base.provenance_id, different_version.provenance_id)
        self.assertNotEqual(base.provenance_id, different_evidence.provenance_id)

    def test_calibration_and_fallback_guardrails(self) -> None:
        with self.assertRaises(ValidationError):
            CalibrationProvenance(
                method="none",
                fitted_on="validation_only",
                score_type="calibrated_probability",
                confidence_available=True,
                confidence_reason=None,
            )
        with self.assertRaises(ValidationError):
            CalibrationProvenance(
                method="platt",
                fitted_on="none",
                score_type="calibrated_probability",
                confidence_available=True,
                confidence_reason=None,
            )
        with self.assertRaises(ValidationError):
            CalibrationProvenance(
                method="none",
                fitted_on="none",
                score_type="raw_change_score",
                confidence_available=False,
                confidence_reason="   ",
            )
        with self.assertRaises(ValidationError):
            build_inference_provenance(
                model_name="rgb_diff_baseline",
                fallback_used=True,
                fallback_reason=" ",
            )

        calibrated = build_inference_provenance(
            model_name="siamese_unet_resnet34",
            decision_threshold=0.42,
            threshold_selected_on="validation_only",
            threshold_selection_criterion="max_f1",
            threshold_reference_split="Forest-Change:val",
            calibration_config=ThresholdAndCalibrationConfig(
                score_type="calibrated_probability",
                decision_threshold=0.42,
                threshold_selected_on="validation_only",
                calibration_method="platt",
                calibration_fitted_on="validation_only",
                confidence_available=True,
            ),
            calibration_version="platt-val-1.0.0",
        )
        self.assertTrue(calibrated.calibration.confidence_available)
        self.assertEqual(calibrated.calibration.score_type, "calibrated_probability")
        self.assertEqual(calibrated.calibration.method, "platt")
        self.assertEqual(calibrated.calibration.calibration_version, "platt-val-1.0.0")
        self.assertIsNone(calibrated.calibration.confidence_reason)
        self.assertEqual(calibrated.threshold.value, 0.42)
        self.assertEqual(calibrated.threshold.selection_criterion, "max_f1")

    def test_checkpoint_hashing_stores_basename_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "best_siamese.pt"
            payload = b"deterministic-checkpoint-bytes"
            ckpt.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()

            self.assertEqual(compute_file_sha256(ckpt), expected_sha)
            prov = build_inference_provenance(
                model_name="siamese_unet_resnet34",
                checkpoint_path=ckpt,
            )
            self.assertEqual(prov.checkpoint_sha256, expected_sha)
            self.assertEqual(prov.checkpoint_ref, "best_siamese.pt")
            self.assertNotIn(tmpdir, prov.model_dump_json())

        with self.assertRaises(ValidationError):
            build_inference_provenance(
                model_name="siamese_unet_resnet34",
                checkpoint_ref="nested/dir/model.pt",
            )
        with self.assertRaises(ValidationError):
            build_inference_provenance(
                model_name="siamese_unet_resnet34",
                checkpoint_sha256="not-a-valid-sha",
            )

    def test_tamper_detection_and_consistency_checks(self) -> None:
        prov = build_inference_provenance(
            model_name="rgb_diff_baseline",
            decision_threshold=0.5,
        )
        tampered = prov.model_dump()
        tampered["threshold"]["value"] = 0.25
        with self.assertRaises(ValidationError):
            InferenceProvenance.model_validate(tampered)

        mismatched_output = {
            "model_name": "rgb_diff_baseline",
            "decision_threshold": 0.8,
            "score_type": "raw_change_score",
            "confidence_available": False,
        }
        with self.assertRaises(ValueError):
            attach_provenance_to_output(mismatched_output, prov)

        valid_output = {
            "model_name": "rgb_diff_baseline",
            "decision_threshold": 0.5,
            "score_type": "raw_change_score",
            "confidence_available": False,
        }
        tagged = attach_provenance_to_output(valid_output, prov)
        verified = verify_output_provenance(tagged)
        self.assertEqual(verified.provenance_id, prov.provenance_id)

        tags = prov.to_tags()
        self.assertEqual(tags["model_version"], MODEL_VERSIONS["rgb_diff_baseline"])
        self.assertEqual(tags["calibration_method"], "none")
        self.assertFalse(tags["confidence_available"])
        self.assertEqual(tags["provenance_id"], prov.provenance_id)

    def test_build_provenance_from_default_ml_config(self) -> None:
        cfg = default_ml_config()
        prov = build_provenance_from_config(cfg, evidence_version=3)
        self.assertEqual(prov.model_name, "rgb_diff_baseline")
        self.assertEqual(prov.dataset_id, "Forest-Change")
        self.assertEqual(prov.dataset_revision, "e8b25bf09c85ec85633d1b1b554f7bb23e47724d")
        self.assertEqual(prov.evidence_version, 3)
        self.assertFalse(prov.calibration.confidence_available)
        self.assertEqual(prov.threshold, ThresholdProvenance(value=0.5, selected_on="baseline_heuristic"))

    def test_rgb_diff_and_contract_attach_provenance(self) -> None:
        before = _make_rgb(2, 2, (0, 100, 0))
        after = _make_rgb(2, 2, (200, 100, 0))
        result = compute_rgb_diff(
            before,
            after,
            decision_threshold=0.4,
            threshold_selected_on="validation_only",
            threshold_selection_criterion="max_f1",
            evidence_version=2,
        )
        assert result.provenance is not None
        self.assertEqual(result.provenance.model_name, "rgb_diff_baseline")
        self.assertEqual(result.provenance.threshold.value, 0.4)
        self.assertEqual(result.provenance.threshold.selected_on, "validation_only")
        self.assertEqual(result.provenance.threshold.selection_criterion, "max_f1")
        self.assertEqual(result.provenance.evidence_version, 2)
        self.assertEqual(verify_output_provenance(result.model_dump()), result.provenance)

        contract = build_default_uncalibrated_contract(
            "BR051",
            crs="EPSG:32721",
            size=(256, 256),
            pixel_size_m=10.0,
        )
        assert contract.provenance is not None
        self.assertEqual(contract.provenance.model_name, "rgb_diff_baseline")
        self.assertFalse(contract.provenance.calibration.confidence_available)
        restored = ChangeMapContract.model_validate(json.loads(contract.model_dump_json()))
        self.assertEqual(restored.provenance, contract.provenance)

    def test_compare_and_pipeline_fallback_attach_provenance(self) -> None:
        before = _make_rgb(4, 4, (0, 100, 0))
        after = _make_rgb(4, 4, (255, 100, 0))
        with mock.patch("ml.compare_change_maps.TORCH_AVAILABLE", False):
            comparison = compare_change_maps(
                before,
                after,
                case_id="BR051",
                rgb_threshold=0.45,
                evidence_version=4,
            )
        assert comparison.provenance is not None
        assert comparison.rgb_diff.provenance is not None
        self.assertEqual(comparison.provenance.provenance_id, comparison.rgb_diff.provenance.provenance_id)
        self.assertTrue(comparison.provenance.fallback_used)
        self.assertIn("PyTorch unavailable", comparison.provenance.fallback_reason or "")
        self.assertEqual(comparison.provenance.threshold.value, 0.45)
        self.assertEqual(comparison.provenance.evidence_version, 4)

        with mock.patch("ml.siamese_unet.TORCH_AVAILABLE", False):
            pipe = run_training_pipeline(
                None,
                None,
                dataset_id="Forest-Change",
                train_config=TrainingConfig(decision_threshold=0.3),
            )
        assert pipe.provenance is not None
        self.assertTrue(pipe.provenance.fallback_used)
        self.assertEqual(pipe.provenance.dataset_id, "Forest-Change")
        self.assertEqual(pipe.provenance.threshold.value, 0.3)


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "PyTorch and torchvision are required for Siamese U-Net provenance tests",
)
class SiameseProvenanceTorchTests(unittest.TestCase):
    def test_checkpointed_pipeline_and_inference_share_checkpoint_sha256(self) -> None:
        torch.manual_seed(7)
        before_t = torch.rand(2, 3, 32, 32)
        after_t = torch.rand(2, 3, 32, 32)
        mask_t = (torch.rand(2, 1, 32, 32) > 0.6).float()
        loader = DataLoader(TensorDataset(before_t, after_t, mask_t), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "siamese_p3t3.pt"
            pipe = run_training_pipeline(
                loader,
                loader,
                dataset_id="Forest-Change",
                train_config=TrainingConfig(
                    epochs=1,
                    decision_threshold=0.45,
                    device="cpu",
                    pretrained_encoder=False,
                    checkpoint_path=str(ckpt),
                ),
            )
            assert pipe.provenance is not None
            expected_sha = compute_file_sha256(ckpt)
            self.assertEqual(pipe.provenance.model_name, "siamese_unet_resnet34")
            self.assertEqual(pipe.provenance.encoder, "resnet34")
            self.assertEqual(pipe.provenance.checkpoint_ref, "siamese_p3t3.pt")
            self.assertEqual(pipe.provenance.checkpoint_sha256, expected_sha)
            self.assertFalse(pipe.provenance.calibration.confidence_available)

            before = _make_rgb(32, 32, (20, 90, 30))
            after = _make_rgb(32, 32, (200, 180, 120))
            summary = compute_siamese_change_map(
                before,
                after,
                checkpoint_path=ckpt,
                decision_threshold=0.45,
                device="cpu",
                evidence_version=5,
            )
            assert summary.provenance is not None
            self.assertEqual(summary.provenance.checkpoint_sha256, expected_sha)
            self.assertEqual(summary.provenance.evidence_version, 5)
            self.assertEqual(verify_output_provenance(summary.model_dump()), summary.provenance)

            comparison = compare_change_maps(
                before,
                after,
                case_id="BR012",
                siamese_model=SiameseUNetResNet34(in_channels=3, pretrained_encoder=False),
                device="cpu",
            )
            assert comparison.provenance is not None
            assert comparison.siamese_unet is not None
            assert comparison.siamese_unet.provenance is not None
            assert comparison.rgb_diff.provenance is not None
            self.assertEqual(
                comparison.provenance.provenance_id,
                comparison.siamese_unet.provenance.provenance_id,
            )
            self.assertNotEqual(
                comparison.rgb_diff.provenance.provenance_id,
                comparison.siamese_unet.provenance.provenance_id,
            )
            self.assertFalse(comparison.rgb_diff.provenance.fallback_used)


if __name__ == "__main__":
    unittest.main()
