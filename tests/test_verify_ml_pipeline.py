"""Tests for CPU-vs-eval pixel parity diagnostics and scripts/verify_ml_pipeline.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ml.cpu_benchmark import verify_pixel_parity
from scripts import verify_ml_pipeline


class CpuParityTests(unittest.TestCase):
    def test_verify_pixel_parity_passes_on_zero_delta(self) -> None:
        profiles = [
            {
                "model": "rgb_diff_baseline",
                "summary": {
                    "pixel_delta_vs_evaluation": {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
                },
            }
        ]
        result = verify_pixel_parity(profiles, max_pixel_delta=0, strict=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["models"]["rgb_diff_baseline"]["max_abs_delta"], 0)

    def test_verify_pixel_parity_fails_and_raises_when_strict(self) -> None:
        profiles = [
            {
                "model": "siamese_unet_resnet34",
                "summary": {
                    "pixel_delta_vs_evaluation": {"tp": 2, "fp": -2, "tn": 0, "fn": 0}
                },
            }
        ]
        result = verify_pixel_parity(profiles, max_pixel_delta=0, strict=False)
        self.assertFalse(result["passed"])
        self.assertEqual(result["models"]["siamese_unet_resnet34"]["max_abs_delta"], 2)
        with self.assertRaises(ValueError):
            verify_pixel_parity(profiles, max_pixel_delta=0, strict=True)


class VerifyMlPipelineTests(unittest.TestCase):
    def test_verify_split_isolation_checks_25_groups_and_no_overlap(self) -> None:
        fake_splits = {
            "train": [SimpleNamespace(group_id=f"g{i}") for i in range(15)],
            "val": [SimpleNamespace(group_id=f"g{i}") for i in range(15, 20)],
            "test": [SimpleNamespace(group_id=f"g{i}") for i in range(20, 25)],
        }
        fake_manifest = SimpleNamespace(
            zero_split_leakage_verified=True,
            splits=fake_splits,
        )
        with mock.patch(
            "scripts.verify_ml_pipeline.load_group_isolated_forest_change_manifest",
            return_value=fake_manifest,
        ):
            res = verify_ml_pipeline.verify_split_isolation(
                Path("dummy.zip"), expected_groups=25
            )
        self.assertTrue(res["passed"])
        self.assertEqual(res["observed_groups"], 25)
        self.assertEqual(res["overlaps"], {})

    def test_cli_writes_json_report_and_returns_zero_on_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "verify.json"
            fake_report = {
                "passed": True,
                "split_isolation": {"passed": True},
                "hash_integrity": {"passed": True},
                "metric_reproducibility": None,
            }
            with mock.patch(
                "scripts.verify_ml_pipeline.verify_pipeline",
                return_value=fake_report,
            ):
                code = verify_ml_pipeline.main(
                    ["--dataset", "dummy.zip", "--output", str(out_path)]
                )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), fake_report)
