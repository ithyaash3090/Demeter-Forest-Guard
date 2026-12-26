"""Phase 2 checkpoint tests: validate Siamese U-Net vs. RGB-diff output alignment
against Bavan's imagery raster dimensions and contracts.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from imagery.demo import build as build_imagery_demo
from ml.alignment_validation import (
    validate_live_imagery_bundle_alignment,
    validate_output_alignment_against_raster,
)
from ml.change_map_contract import PHASE1_GRID_PRESETS, build_default_uncalibrated_contract
from ml.rgb_diff import compute_rgb_diff
from ml.siamese_unet import TORCH_AVAILABLE, TORCHVISION_AVAILABLE

if TORCH_AVAILABLE:
    import torch

    from ml.siamese_unet import SiameseUNetResNet34


def _make_rgb(width: int, height: int, value: tuple[int, int, int]) -> list[list[list[int]]]:
    return [[list(value) for _ in range(width)] for _ in range(height)]


class Phase2MLAlignmentTests(unittest.TestCase):
    def test_rejects_misaligned_frame_grids_in_manifest(self) -> None:
        manifest = {
            "case_id": "MISALIGNED-01",
            "frames": [
                {
                    "role": "A",
                    "acquired": "2024-07-01",
                    "grid": {
                        "crs": "EPSG:32722",
                        "size": [32, 32],
                        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
                        "pixel_size_m": 10.0,
                    },
                },
                {
                    "role": "B",
                    "acquired": "2025-07-01",
                    "grid": {
                        "crs": "EPSG:32722",
                        "size": [64, 64],
                        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
                        "pixel_size_m": 10.0,
                    },
                },
            ],
        }
        rgb_res = compute_rgb_diff(_make_rgb(32, 32, (0, 0, 0)), _make_rgb(32, 32, (10, 10, 10)))
        with self.assertRaises(ValueError):
            validate_output_alignment_against_raster(manifest, rgb_res)

    def test_detects_model_vs_rgb_dimension_and_contract_mismatches(self) -> None:
        preset = PHASE1_GRID_PRESETS["BR051"]
        manifest = {
            "case_id": "BR051",
            "frames": [
                {
                    "role": "A",
                    "acquired": "2023-07-12",
                    "grid": {
                        "crs": preset["crs"],
                        "size": list(preset["size"]),
                        "transform": [10.0, 0.0, 380000.0, 0.0, -10.0, 8945000.0],
                        "pixel_size_m": preset["pixel_size_m"],
                    },
                }
            ],
        }
        width, height = preset["size"]  # type: ignore[misc]
        rgb_res = compute_rgb_diff(
            _make_rgb(width, height, (0, 100, 0)),
            _make_rgb(width, height, (120, 80, 40)),
        )
        bad_siamese_scores = [[0.2] * (width // 2) for _ in range(height // 2)]
        bad_contract = build_default_uncalibrated_contract(
            "BR051",
            crs="EPSG:32722",  # Wrong UTM zone for BR051
            size=(width, height),
            pixel_size_m=10.0,
        )

        report = validate_output_alignment_against_raster(
            manifest,
            rgb_res,
            siamese_score_map=bad_siamese_scores,
            contract=bad_contract,
            strict=False,
        )
        self.assertFalse(report.passed)
        self.assertTrue(report.rgb_diff_aligned)
        self.assertFalse(report.siamese_aligned)
        self.assertFalse(report.contract_aligned)
        self.assertGreaterEqual(len(report.errors), 2)

    def test_live_imagery_demo_rgb_fallback_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            build_imagery_demo(tmpdir, cloudy=False)
            with mock.patch("ml.alignment_validation.TORCH_AVAILABLE", False):
                report = validate_live_imagery_bundle_alignment(
                    Path(tmpdir) / "SIM-CLEAR",
                    allow_rgb_fallback=True,
                    strict=True,
                )
        self.assertTrue(report.passed)
        self.assertEqual((report.expected_width, report.expected_height), (32, 32))
        self.assertEqual(report.expected_crs, "LOCAL_SYNTHETIC")
        self.assertTrue(report.rgb_diff_aligned)
        self.assertIsNone(report.siamese_aligned)
        self.assertTrue(report.contract_aligned)

    @unittest.skipUnless(
        TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
        "PyTorch and torchvision are required for Siamese U-Net alignment test",
    )
    def test_live_imagery_demo_siamese_vs_rgb_alignment(self) -> None:
        model = SiameseUNetResNet34(in_channels=3, pretrained_encoder=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            for cloudy, case_name in ((False, "SIM-CLEAR"), (True, "SIM-CLOUD")):
                build_imagery_demo(tmpdir, cloudy=cloudy)
                report = validate_live_imagery_bundle_alignment(
                    Path(tmpdir) / case_name,
                    siamese_model=model,
                    device="cpu",
                    allow_rgb_fallback=False,
                    strict=True,
                )
                self.assertTrue(report.passed)
                self.assertEqual((report.expected_width, report.expected_height), (32, 32))
                self.assertTrue(report.rgb_diff_aligned)
                self.assertTrue(report.siamese_aligned)
                self.assertTrue(report.contract_aligned)
                self.assertEqual(report.errors, [])

    @unittest.skipUnless(
        TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
        "PyTorch and torchvision are required for tensor alignment validation",
    )
    def test_validates_xingu_preset_tensor_dimensions(self) -> None:
        preset = PHASE1_GRID_PRESETS["para_hotspot_xingu"]
        width, height = preset["size"]  # type: ignore[misc]
        manifest = {
            "case_id": "para_hotspot_xingu",
            "frames": [
                {
                    "role": "A",
                    "acquired": "2025-08-12",
                    "grid": {
                        "crs": preset["crs"],
                        "size": [width, height],
                        "transform": [10.0, 0.0, 410000.0, 0.0, -10.0, 9685000.0],
                        "pixel_size_m": preset["pixel_size_m"],
                    },
                }
            ],
        }
        rgb_res = compute_rgb_diff(
            _make_rgb(width, height, (20, 90, 30)),
            _make_rgb(width, height, (20, 90, 30)),
        )
        siamese_tensor = torch.zeros(1, 1, height, width)
        contract = build_default_uncalibrated_contract(
            "para_hotspot_xingu",
            crs=str(preset["crs"]),
            size=(width, height),
            pixel_size_m=float(preset["pixel_size_m"]),  # type: ignore[arg-type]
            transform=(10.0, 0.0, 410000.0, 0.0, -10.0, 9685000.0),
        )
        report = validate_output_alignment_against_raster(
            manifest,
            rgb_res,
            siamese_score_map=siamese_tensor,
            contract=contract,
            strict=True,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.siamese_aligned)
