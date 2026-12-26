"""Regression checks for the browser's local RGB overlay export."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rasterio.transform import from_origin

from scripts.frontend_layers import difference_layers, fire_layer


class PreviewLayerTests(unittest.TestCase):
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
