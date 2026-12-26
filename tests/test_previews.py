import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from imagery.previews import COLORS, class_map, classify, render


class PreviewTests(unittest.TestCase):
    def test_all_classes_have_distinct_colors(self):
        pixels = class_map(np.arange(12, dtype="uint8"))
        self.assertEqual(pixels.shape, (12, 3))
        self.assertEqual(len(set(COLORS)), 12)
        for value, rgb in enumerate(pixels):
            self.assertEqual(rgb.tobytes().hex().upper(), COLORS[value])

    def test_coverage_extremes(self):
        for label, expected_valid, expected_cloud in ((0, 0, 0), (4, 1, 0), (9, 0, 1), (7, 1, 0)):
            valid, cloud = classify(np.full((8, 8), label))
            self.assertEqual(valid.mean(), expected_valid)
            self.assertEqual(cloud.mean(), expected_cloud)
            self.assertFalse(np.any(valid & cloud))

    def test_cloud_shadow_and_nodata_are_distinct(self):
        valid, cloud = classify(np.arange(12))
        self.assertEqual(np.flatnonzero(valid).tolist(), [4, 5, 6, 7])
        self.assertEqual(np.flatnonzero(cloud).tolist(), [8, 9, 10])
        with self.assertRaises(ValueError):
            classify(np.array([255], dtype="uint8"))

    def test_pixels_and_shifted_grid(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "A").mkdir()
            t = from_origin(420000, 9700000, 10, 10)
            for name, count in [("rgb", 3), ("scl", 1)]:
                with rasterio.open(folder / name, "w", driver="GTiff", count=count,
                                   width=2, height=2, dtype="uint8", crs="EPSG:32722",
                                   transform=t) as dst:
                    dst.write(np.array([[[0, 3], [4, 9]]] * count, dtype="uint8"))
            frame = dict(role="A", rgb="rgb", scl="scl",
                         grid=dict(size=[2, 2], crs="EPSG:32722", transform=list(t)[:6]))
            result = render(folder, frame)
            self.assertEqual(result["valid_fraction"], 0.25)
            self.assertEqual(result["vegetation_fraction"], 0.25)
            with Image.open(folder / result["classification"]) as classes:
                self.assertEqual(classes.getpixel((0, 1)), (25, 118, 78))
            self.assertEqual(result["valid_pixels"], 1)
            self.assertEqual(result["cloud_pixels"], 1)
            self.assertEqual(result["scl_counts"]["3"], 1)
            self.assertEqual(sum(result["scl_counts"].values()), 4)
            with Image.open(folder / result["valid"]) as valid:
                self.assertEqual(list(valid.tobytes()), [0, 0, 255, 0])
            with Image.open(folder / result["cloud"]) as cloud:
                self.assertEqual(list(cloud.getchannel("A").tobytes()), [0, 0, 0, 175])
            frame["grid"]["transform"][2] += 10
            with self.assertRaises(ValueError):
                render(folder, frame)
