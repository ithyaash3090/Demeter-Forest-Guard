import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.transform import from_origin

from imagery.align import align, grid_of, warp


class AlignmentTests(unittest.TestCase):
    def test_unknown_sites_cannot_silently_fall_back(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text('{"sites":[{"site_id":"para_hotspot_xingu"}]}')
            for site in ["BR051", "../outside"]:
                with self.assertRaises(ValueError):
                    align(site, root, root / "output")
            self.assertFalse((root / "output").exists())

    def test_labels_shift_and_nonoverlap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def create(name, x, scale):
                with rasterio.open(root / name, "w", driver="GTiff", width=2,
                                   height=2, count=1, dtype="uint8", crs="EPSG:32722",
                                   transform=from_origin(x, 9700000, scale, scale)) as dst:
                    dst.write(np.array([[4, 9], [3, 6]], dtype="uint8"), 1)

            create("base.tif", 400000, 10)
            create("coarse.tif", 399990, 20)
            create("far.tif", 500000, 10)
            with rasterio.open(root / "base.tif") as ref:
                warp(root / "coarse.tif", root / "out.tif", ref, categorical=True)
                with rasterio.open(root / "out.tif") as out:
                    self.assertEqual(grid_of(out), grid_of(ref))
                    self.assertEqual(out.read(1).tolist(), [[4, 9], [4, 9]])
                with self.assertRaises(ValueError):
                    warp(root / "far.tif", root / "bad.tif", ref)
            with rasterio.open(root / "coarse.tif") as src:
                with self.assertRaises(ValueError):
                    grid_of(src)
