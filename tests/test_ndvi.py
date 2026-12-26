import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

from imagery.align import grid_of
from imagery.ndvi import compare, ndvi, read_frame


class NDVITests(unittest.TestCase):
    def test_signed_unsigned_bands_and_high_values(self):
        red = np.array([3, 20000], dtype="uint16")
        nir = np.array([1, 60000], dtype="uint16")
        np.testing.assert_allclose(ndvi(red, nir, np.array([4, 5])), [-.5, .5])

    def test_shadow_cloud_nodata_and_nonfinite(self):
        values = ndvi([1, 1, 0, 0, np.nan], [4, 4, 0, 5, 1], np.array([3, 9, 4, 4, 4]))
        self.assertTrue(np.isnan(values).all())

    def test_inclusive_threshold_recovery_and_unknown(self):
        a = np.array([.45, .44, .7, .7, np.nan])
        b = np.array([.25, .1, .5, .8, .1])
        drop, mask = compare(a, b)
        np.testing.assert_allclose(drop, [.2, .34, .2, -.1, np.nan])
        np.testing.assert_array_equal(mask, [1, 0, 1, 0, 255])

    def test_no_broadcasting(self):
        with self.assertRaises(ValueError):
            ndvi([1], [2, 3], np.array([4, 4]))

    def test_shifted_source_rejected(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "red.tif"
            with rasterio.open(path, "w", driver="GTiff", count=1, width=2, height=2,
                               dtype="uint16", crs="EPSG:32720",
                               transform=rasterio.Affine(10, 0, 381920, 0, -10, 8943720)) as dst:
                grid = grid_of(dst)
            grid["transform"][2] += 10
            with self.assertRaisesRegex(ValueError, "grid"):
                read_frame(path.parent, {"red": path.name, "grid": grid})
