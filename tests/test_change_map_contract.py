"""Unit tests for the Phase 1 ML change-map contract (P1-T4)."""

from __future__ import annotations

import json
import unittest

from pydantic import ValidationError

from ml.change_map_contract import (
    DEFAULT_DECISION_THRESHOLD,
    PHASE1_GRID_PRESETS,
    ChangeMapContract,
    ChangeMapGrid,
    build_default_uncalibrated_contract,
)


class ChangeMapContractTests(unittest.TestCase):
    def test_xingu_default_uncalibrated_contract(self) -> None:
        preset = PHASE1_GRID_PRESETS["para_hotspot_xingu"]
        contract = build_default_uncalibrated_contract(
            "para_hotspot_xingu",
            crs=str(preset["crs"]),
            size=preset["size"],  # type: ignore[arg-type]
            pixel_size_m=float(preset["pixel_size_m"]),
        )
        self.assertEqual(contract.contract_version, 1)
        self.assertEqual(contract.grid.size, (512, 512))
        self.assertEqual(contract.grid.pixel_size_m, 10.0)
        self.assertEqual(contract.grid.crs, "EPSG:32722")
        self.assertEqual(contract.score_type, "raw_change_score")
        self.assertFalse(contract.confidence_available)
        self.assertEqual(contract.display_mode, "change_score_only")
        self.assertIsNotNone(contract.confidence_reason)
        self.assertEqual(contract.decision_threshold, DEFAULT_DECISION_THRESHOLD)

    def test_br051_json_round_trip(self) -> None:
        contract = build_default_uncalibrated_contract(
            "BR051",
            crs="EPSG:32720",
            size=(256, 256),
            pixel_size_m=10.0,
            transform=(10.0, 0.0, 381920.0, 0.0, -10.0, 8943720.0),
        )
        payload = json.loads(contract.model_dump_json())
        restored = ChangeMapContract.model_validate(payload)
        self.assertEqual(restored, contract)
        self.assertEqual(restored.grid.crs, PHASE1_GRID_PRESETS["BR051"]["crs"])

    def test_unavailable_confidence_rejects_calibrated_score_type(self) -> None:
        with self.assertRaises(ValidationError):
            ChangeMapContract(
                case_id="para_hotspot_xingu",
                model_name="rgb_diff_baseline",
                grid=ChangeMapGrid(crs="EPSG:32722", size=(512, 512), pixel_size_m=10.0),
                score_type="calibrated_probability",
                confidence_available=False,
                confidence_reason="Not calibrated",
                decision_threshold=0.5,
            )

    def test_available_confidence_requires_calibrated_score_type(self) -> None:
        with self.assertRaises(ValidationError):
            ChangeMapContract(
                case_id="BR012",
                model_name="siamese_unet_resnet34",
                grid=ChangeMapGrid(crs="EPSG:32721", size=(256, 256), pixel_size_m=10.0),
                score_type="raw_change_score",
                confidence_available=True,
                decision_threshold=0.5,
            )

        calibrated = ChangeMapContract(
            case_id="BR012",
            model_name="siamese_unet_resnet34",
            grid=ChangeMapGrid(crs="EPSG:32721", size=(256, 256), pixel_size_m=10.0),
            score_type="calibrated_probability",
            confidence_available=True,
            decision_threshold=0.5,
        )
        self.assertEqual(calibrated.display_mode, "change_score_and_confidence")

    def test_unavailable_confidence_requires_reason(self) -> None:
        with self.assertRaises(ValidationError):
            ChangeMapContract(
                case_id="para_hotspot_xingu",
                model_name="rgb_diff_baseline",
                grid=ChangeMapGrid(crs="EPSG:32722", size=(512, 512), pixel_size_m=10.0),
                score_type="raw_change_score",
                confidence_available=False,
                confidence_reason="   ",
                decision_threshold=0.5,
            )

    def test_invalid_grid_dimensions_and_threshold_fail(self) -> None:
        with self.assertRaises(ValidationError):
            ChangeMapGrid(crs="EPSG:32722", size=(0, 512), pixel_size_m=10.0)
        with self.assertRaises(ValidationError):
            ChangeMapGrid(crs="EPSG:32722", size=(512, 512), pixel_size_m=-10.0)
        with self.assertRaises(ValidationError):
            build_default_uncalibrated_contract(
                "para_hotspot_xingu",
                crs="EPSG:32722",
                size=(512, 512),
                decision_threshold=1.5,
            )


if __name__ == "__main__":
    unittest.main()
