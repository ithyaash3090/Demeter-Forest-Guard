import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS

from scripts.check_scene_quality import expected_scene, percent
from scripts.frontend_layers import usable_hectares


class SceneQualityTests(unittest.TestCase):
    def test_rounding_hides_neither_tiny_clouds_nor_gaps(self):
        for count, total, expected in ((0, 10, "0%"), (1, 2000, "<0.1%"),
                                       (1, 1000, "0.1%"), (1, 16, "6.3%"),
                                       (1999, 2000, ">99.9%"), (1, 1, "100%")):
            with self.subTest(count=count, total=total):
                self.assertEqual(percent(count, total), expected)
        for args in ((1, 0), (-1, 2), (3, 2)):
            with self.assertRaises(ValueError):
                percent(*args)

    def test_area_requires_known_projected_scale(self):
        mask = np.array([[True, False], [False, True]])
        transform = Affine(10, 0, 500000, 0, -10, 9000000)
        crs = CRS.from_epsg(32720)
        grid = (crs, transform, mask.shape)
        self.assertIsNone(usable_hectares("grid", mask))
        self.assertIsNone(usable_hectares((crs, None, mask.shape), mask))
        self.assertEqual(usable_hectares(grid, mask), 0.02)
        self.assertEqual(usable_hectares(grid, mask & False), 0)
        for projection in (None, CRS.from_epsg(4326), CRS.from_epsg(3857)):
            self.assertIsNone(usable_hectares((projection, transform, mask.shape), mask))
        self.assertIsNone(usable_hectares((crs, Affine.scale(20, -20), mask.shape), mask))
        with self.assertRaises(ValueError):
            usable_hectares(grid, mask[:1])

    def test_independent_scl_read_uses_class_counts_and_aligned_bounds(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name, size in (("visual_rgb.tif", 4), ("SCL.tif", 2)):
                step = 40 / size
                with rasterio.open(folder / name, "w", driver="GTiff", width=size,
                                   height=size, count=1, dtype="uint8", crs="EPSG:32720",
                                   transform=Affine(step, 0, 500000, 0, -step, 9000000)) as dst:
                    if size == 2:
                        dst.write(np.array([[4, 7], [3, 9]], dtype="uint8"), 1)
            path = folder / "visual_preview.png"
            self.assertEqual(expected_scene(path), {"Usable pixels": "50%", "Cloud cover": "25%",
                                                    "Usable image footprint": "0.08 ha"})
            with rasterio.open(folder / "SCL.tif", "r+") as dst:
                dst.transform = Affine(20, 0, 500020, 0, -20, 9000000)
            with self.assertRaisesRegex(ValueError, "footprints"):
                expected_scene(path)
