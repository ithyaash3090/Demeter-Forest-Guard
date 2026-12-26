"""Unit tests for ML configuration schema and dataset permission guardrails."""

import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from ml.config import (
    ChangeMapGridContract,
    DatasetSplitConfig,
    ModelArchitectureConfig,
    ThresholdAndCalibrationConfig,
    default_ml_config,
    load_ml_config,
)


class MLConfigSchemaTests(unittest.TestCase):
    def test_default_ml_config_loads_and_validates(self) -> None:
        cfg = default_ml_config()
        self.assertEqual(cfg.schema_version, "1.0.0")
        self.assertEqual(cfg.primary_split.dataset_id, "Forest-Change")
        self.assertEqual(cfg.primary_split.linked_groups, 25)
        self.assertEqual(
            (
                cfg.primary_split.train_pairs,
                cfg.primary_split.val_pairs,
                cfg.primary_split.test_pairs,
            ),
            (232, 49, 53),
        )
        self.assertTrue(cfg.model.rgb_fallback_enabled)
        self.assertFalse(cfg.calibration.confidence_available)
        self.assertEqual(cfg.calibration.score_type, "raw_change_score")

    def test_forest_change_requires_intact_groups_and_split_counts(self) -> None:
        with self.assertRaises(ValidationError):
            DatasetSplitConfig(
                dataset_id="Forest-Change",
                linked_groups=24,
                train_pairs=232,
                val_pairs=49,
                test_pairs=53,
                enforce_group_isolation=True,
            )

        with self.assertRaises(ValidationError):
            DatasetSplitConfig(
                dataset_id="Forest-Change",
                linked_groups=25,
                train_pairs=232,
                val_pairs=49,
                test_pairs=53,
                enforce_group_isolation=False,
            )

    def test_calibration_guardrail_blocks_uncalibrated_confidence(self) -> None:
        with self.assertRaises(ValidationError):
            ThresholdAndCalibrationConfig(
                score_type="raw_change_score",
                calibration_method="none",
                calibration_fitted_on="none",
                confidence_available=True,
            )

        with self.assertRaises(ValidationError):
            ThresholdAndCalibrationConfig(
                score_type="calibrated_probability",
                calibration_method="platt",
                calibration_fitted_on="none",
                confidence_available=True,
            )

        calibrated = ThresholdAndCalibrationConfig(
            score_type="calibrated_probability",
            decision_threshold=0.42,
            threshold_selected_on="validation_only",
            calibration_method="platt",
            calibration_fitted_on="validation_only",
            confidence_available=True,
        )
        self.assertTrue(calibrated.confidence_available)

    def test_rgb_fallback_cannot_be_disabled(self) -> None:
        with self.assertRaises(ValidationError):
            ModelArchitectureConfig(rgb_fallback_enabled=False)

    def test_change_map_grid_requires_positive_dimensions(self) -> None:
        with self.assertRaises(ValidationError):
            ChangeMapGridContract(width=0, height=512, pixel_size_m=10.0, crs_family="UTM")

    def test_jl1_cd_trees_must_remain_separate_from_forest_change(self) -> None:
        payload = json.loads(
            (Path(__file__).resolve().parents[1] / "ml" / "default_config.json").read_text(
                encoding="utf-8"
            )
        )
        payload["dataset_permissions"][1]["keep_separate_from_forest_change"] = False
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_config.json"
            bad_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_ml_config(bad_path)


if __name__ == "__main__":
    unittest.main()
