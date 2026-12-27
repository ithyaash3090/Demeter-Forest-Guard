"""Regression checks for the browser's local RGB overlay export."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from rasterio.transform import from_origin

from scripts.frontend_layers import add_layers, difference_layers, fire_layer, followup_layers, pair_counts


class PreviewLayerTests(unittest.TestCase):
    def test_comparison_counts_include_new_followup_flags(self):
        valid = np.ones((1, 4), bool)
        missing = np.zeros_like(valid)
        b, c = np.array([[True, False, False, False]]), np.array([[True, True, True, False]])
        self.assertEqual(pair_counts(valid, c), dict(total=4, usable=4, flagged=3))
        self.assertEqual(followup_layers(valid, valid, valid, b, c)[0]["persistent"], 1)
        self.assertIsNone(pair_counts(missing, missing)["flagged"])
        self.assertEqual(pair_counts(valid, missing)["flagged"], 0)
        for rejected in (valid.T, missing, valid.astype(int)):
            with self.assertRaises(ValueError):
                pair_counts(rejected, c)

    def test_followup_partitions_initial_flags_on_the_original_grid(self):
        # Columns 0-2: persistent, below threshold, obscured. 3-5: invalid A/B or C-only.
        valid_a = np.array([[1, 1, 1, 0, 1, 1]], bool)
        valid_b = np.array([[1, 1, 1, 1, 0, 1]], bool)
        valid_c = np.array([[1, 1, 0, 1, 1, 1]], bool)
        initial = np.array([[1, 1, 1, 1, 1, 0]], bool)
        later = np.array([[1, 0, 1, 1, 1, 1]], bool)
        summary, layers = followup_layers(valid_a, valid_b, valid_c, initial, later)
        self.assertEqual(summary, dict(total=6, usable_ab=4, flagged=3, visible=2,
                                       persistent=1, state="needs_clearer_imagery"))
        for column, name in enumerate(("persistent", "below", "obscured")):
            self.assertEqual(layers[name].getbbox(), (column, 0, column + 1, 1))
        with self.assertRaisesRegex(ValueError, "aligned"):
            followup_layers(valid_a, valid_b, valid_c.T, initial, later)

    def test_coverage_gate_uses_exact_denominators_and_preserves_empty_review(self):
        all_valid = np.ones((10, 10), bool)
        empty = np.zeros_like(all_valid)
        for count, expected in ((69, "needs_clearer_imagery"), (70, "eligible")):
            limited = np.arange(100).reshape(10, 10) < count
            for b, c in ((limited, all_valid), (all_valid, limited)):
                summary, _ = followup_layers(all_valid, b, c, all_valid, empty)
                self.assertEqual(summary["state"], expected)
                self.assertEqual(summary["visible"], count)
                self.assertEqual(summary["persistent"], 0)
        summary, layers = followup_layers(all_valid, all_valid, empty, empty, empty)
        self.assertEqual(summary["state"], "open_review")
        self.assertEqual(layers, {})

    def test_staging_writes_only_the_obscured_flags_for_clouded_c(self):
        valid = np.ones((2, 2), bool)
        cloudy = ~valid
        dark = np.zeros((2, 2, 3), "uint8")
        light = dark.copy()
        light[1, 0] = 255
        observations = [(dark, valid, cloudy, "grid"), (light, valid, cloudy, "grid"),
                        (light, cloudy, valid, "grid")]
        index = {"frames": [{"role": role, "acquired": f"202{year}-01-01", "layers": {}}
                            for year, role in enumerate("ABC")]}
        with TemporaryDirectory() as tmp, patch("scripts.frontend_layers.read_frame", side_effect=observations):
            add_layers(index, list("ABC"), Path(tmp), None)
            a, b, c = index["frames"]
            self.assertNotIn("followup", a)
            self.assertNotIn("comparison", a)
            self.assertEqual(b["comparison"], dict(total=4, usable=4, flagged=1))
            self.assertEqual(c["comparison"], dict(total=4, usable=0, flagged=None))
            self.assertNotIn("pixel_area_m2", b)
            self.assertNotIn("followup", b)
            self.assertEqual(c["followup"]["flagged"], 1)
            self.assertEqual(c["followup"]["visible"], 0)
            self.assertEqual(c["followup"]["state"], "needs_clearer_imagery")
            self.assertEqual(set(c["layers"]), {"cloud", "obscured"})
            with Image.open(Path(tmp) / c["layers"]["obscured"]) as image:
                self.assertEqual(image.getbbox(), (0, 1, 1, 2))

    def test_excluded_pixels_are_transparent_on_both_overlays(self):
        before = np.zeros((4, 4, 3), dtype="uint8")
        after = np.full_like(before, 255)
        valid = np.ones((4, 4), dtype=bool)
        valid[0, 0] = False
        outline, heat, threshold = difference_layers(before, after, valid)
        self.assertEqual(threshold, 0.5)
        self.assertEqual(outline.getpixel((0, 0))[3], 0)
        self.assertEqual(heat.getpixel((0, 0))[3], 0)
        self.assertEqual(outline.getpixel((3, 3))[3], 255)
        self.assertGreater(heat.getpixel((3, 3))[3], 0)
        self.assertEqual(outline.getpixel((2, 2))[3], 0)

    def test_fire_context_uses_the_tile_and_comparison_interval(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fires.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["latitude", "longitude", "alert__date"])
                writer.writerow([2, 2, "2026-10-08"])
                writer.writerow([20, 20, "2026-10-10"])
                writer.writerow([4, 4, "2026-11-12"])
            grid = ("EPSG:4326", from_origin(0, 5, 0.1, 0.1), (50, 50))
            image, count = fire_layer(path, grid, "2026-10-01", "2026-10-15")
            self.assertEqual(count, 1)
            self.assertGreater(image.getpixel((20, 30))[3], 0)
            self.assertEqual(image.getpixel((40, 10))[3], 0)
            self.assertEqual(fire_layer(path, grid, "2023-01-01", "2024-01-01"), (None, 0))
