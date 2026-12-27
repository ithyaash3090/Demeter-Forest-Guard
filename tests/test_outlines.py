import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from PIL import Image
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from imagery.outlines import build_outlines, polygons, render

GRID = dict(crs="EPSG:32720", transform=[10, 0, 381920, 0, -10, 8943720])


def write_pair(root, pair, values, shift=0, baseline="first"):
    affine = rasterio.Affine(10, 0, 381920 + 10 * shift, 0, -10, 8943720)
    with rasterio.open(root / f"candidate_{pair}.tif", "w", driver="GTiff", count=1,
                       width=3, height=1, crs=GRID["crs"], transform=affine,
                       dtype="uint8", nodata=255) as dst:
        dst.write(np.array([values], dtype="uint8"), 1)
        day = 2 if pair == "AB" else 3
        dst.update_tags(roles=pair, case_id="fixture", scenes=f"{baseline},{pair[1]}",
                        min_baseline=.45, min_drop=.20, dates=f"2023-01-01,2023-01-0{day}")


class OutlineTests(unittest.TestCase):
    def test_hole_and_diagonal_roundtrip(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[:3, :3] = True
        mask[1, 1] = False
        mask[3, 3] = True
        items = polygons(mask, GRID, {})["features"]
        self.assertEqual(len(items), 2)
        geoms = [transform_geom("EPSG:4326", GRID["crs"], f["geometry"]) for f in items]
        restored = rasterize(geoms, out_shape=mask.shape, transform=rasterio.Affine(*GRID["transform"]))
        np.testing.assert_array_equal(restored, mask)
        np.testing.assert_array_equal(np.asarray(render(mask, "B"))[:, :, 3] > 0, mask)

    def test_border_and_fill(self):
        alpha = np.asarray(render(np.ones((3, 3), dtype=bool), "C"))[:, :, 3]
        self.assertEqual(alpha[0, 0], 255)
        self.assertEqual(alpha[1, 1], 48)

    def test_exclude_hidden_and_new_pixels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pair(root, "AB", [1, 1, 0])
            write_pair(root, "AC", [1, 255, 1])
            layers = build_outlines(root)
            self.assertEqual(layers["A"]["meaning"], "reference_for_B")
            self.assertEqual(layers["C"]["unobserved_initial_pixels"], 1)
            self.assertEqual(layers["C"]["pixels"], 1)
            with Image.open(root / "C/outline.png") as image:
                self.assertEqual(np.asarray(image)[0, :, 3].tolist(), [255, 0, 0])
            write_pair(root, "AC", [255, 255, 255])
            build_outlines(root)
            result = json.loads((root / "C/outline.geojson").read_text())
            self.assertEqual(result["features"], [])
            self.assertEqual(result["unobserved_initial_pixels"], 2)

    def test_reject_shift_mixed_sources_and_invalid_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pair(root, "AB", [1, 1, 0])
            for values, options in [([0, 0, 1], dict(shift=1)), ([0, 0, 1], dict(baseline="bad")),
                                    ([1, 2, 3], {})]:
                write_pair(root, "AC", values, **options)
                with self.assertRaises(ValueError):
                    build_outlines(root)
