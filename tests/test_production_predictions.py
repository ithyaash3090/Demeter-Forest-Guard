import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from scripts.audit_predictions import audit, measure
from scripts.model_masks import digest, model_heatmap, overlay, recount
from scripts.predict_sites import catalogue, main, verify_grid


class ProductionTests(unittest.TestCase):
    def test_build_flags_reach_generator(self):
        with patch("scripts.predict_sites.generate") as generate:
            main(
                [
                    "--checkpoint",
                    "v1.pt",
                    "--output",
                    "dist/evidence",
                    "--datasets",
                    "input",
                ]
            )
        generate.assert_called_once_with(
            Path("v1.pt"), Path("input"), Path("dist/evidence")
        )

    def test_all_site_ids_and_acquisitions_match_api(self):
        sites, primary = catalogue()
        self.assertEqual((len(sites), len(primary)), (102, 5))
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(db_path=Path(tmp) / "audit.sqlite3", include_archive=True)
            with TestClient(app) as client:
                listing = client.get("/api/cases").raise_for_status().json()
                ids = [
                    row["case_id"]
                    for state in ("ranked", "open_review", "needs_clearer_imagery")
                    for row in listing[state]
                    if row["case_id"] in sites
                ]
                self.assertCountEqual(ids, list(sites))
                for site, meta in sites.items():
                    case = (
                        client.get(f"/api/cases/{site}/export")
                        .raise_for_status()
                        .json()["case"]
                    )
                    self.assertEqual(case["case_id"], site)
                    for actual, expected in zip(
                        case["frames"], meta["frames"], strict=True
                    ):
                        for key in ("role", "stac_id", "acquired"):
                            self.assertEqual(actual[key], expected[key], (site, key))

    def test_heat_rim_does_not_expand_or_hide_detections(self):
        valid = np.ones((7, 7), bool)
        valid[0, 1] = False
        scores = np.full(valid.shape, 0.08)
        scores[1:6, 1:6] = 0.17
        scores[0, 0] = scores[0, 1] = 1
        heat = np.asarray(model_heatmap(scores, valid, 0.17))
        np.testing.assert_array_equal(
            (heat[..., 1] == 0) & (heat[..., 3] > 0), valid & (scores >= 0.17)
        )
        self.assertEqual(heat[0, 1, 3], 0)
        self.assertLess(heat[6, 6, 3], 20)
        self.assertEqual(heat[1, 2, 3], 255)
        self.assertEqual(heat[0, 0, 3], 255)
        self.assertLess(heat[3, 3, 3], 255)

    def test_area_and_temporal_review_exclude_obscured_pixels(self):
        valid = [np.ones((1, 5), bool) for _ in range(3)]
        valid[2][0, 1] = False
        images = [np.zeros((1, 5, 3), np.uint8) for _ in range(3)]
        images[1][0, 4] = 255
        masks = [
            overlay(valid[1], np.array([[1, 1, 1, 0, 0]], bool)),
            overlay(valid[2], np.array([[1, 0, 0, 1, 0]], bool)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for role, mask in zip("BC", masks):
                mask.save(folder / f"model-{role}.png")
            entry = {"counts": recount(masks)}
            result = measure(folder, images, valid, entry)
            self.assertEqual(result["AB"]["predicted_ha"], 0.03)
            self.assertEqual(result["AB"]["rgb_only_pixels"], 1)
            self.assertEqual(result["AC"]["predicted_ha"], 0.02)
            self.assertEqual(result["persistent_ha"], 0.01)
            self.assertEqual((result["visible_b_only"], result["obscured_b"]), (1, 1))
            valid[2][0, 1:3] = [True, False]
            with self.assertRaisesRegex(ValueError, "coverage"):
                measure(folder, images, valid, entry)

    def test_no_joint_support_does_not_become_zero_hectares(self):
        a = np.ones((1, 1), bool)
        b = np.zeros_like(a)
        masks = [overlay(b, b), overlay(a, b)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for role, mask in zip("BC", masks):
                mask.save(folder / f"model-{role}.png")
            row = measure(
                folder, [np.zeros((1, 1, 3))] * 3, [a, b, a], {"counts": recount(masks)}
            )
            self.assertIsNone(row["AB"]["predicted_ha"])
            self.assertEqual(row["AC"]["predicted_ha"], 0)
            self.assertIsNone(row["persistent_ha"])

    def test_archived_validity_cannot_shift_while_retaining_the_same_count(self):
        valid = np.eye(256, dtype=bool)
        frame = {
            "pixel_area_m2": 100,
            "usable_hectares": 2.56,
            "role": "A",
            "acquired": "2023-07-12",
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "A-2023-07-12-valid.png"
            Image.fromarray(valid).save(path)
            manifest = {"frames": [frame], "sha256": {path.name: digest(path)}}
            verify_grid(folder, manifest, [valid], archived=True, from_rasters=False)
            shifted = np.roll(valid, 1, axis=0)
            Image.fromarray(shifted).save(path)
            with self.assertRaisesRegex(ValueError, "validity"):
                verify_grid(
                    folder, manifest, [shifted], archived=True, from_rasters=False
                )
            with self.assertRaisesRegex(ValueError, "validity"):
                verify_grid(folder, manifest, [valid], archived=True, from_rasters=True)
            frame["pixel_area_m2"] = 400
            with self.assertRaisesRegex(ValueError, "footprint"):
                verify_grid(
                    folder, manifest, [valid], archived=False, from_rasters=True
                )

    def test_incomplete_replay_cannot_publish_an_index(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("scripts.audit_predictions.load_original"),
        ):
            root = Path(tmp)
            report = audit(root / "test.pt", root, root)
            self.assertEqual(report["verified"], 0)
            self.assertEqual(len(report["sites"]), 102)
            self.assertFalse(report["confidence_available"])
            self.assertTrue(
                all(row["status"] == "missing" for row in report["sites"].values())
            )
            self.assertFalse((root / "model-results.json").exists())
