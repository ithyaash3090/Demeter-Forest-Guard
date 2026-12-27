"""Regression tests for cell geometry, evidence conservation and offline export."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from imagery.cells import partition, read_masks, summarize, windows
from imagery.review_page import inspector


def example(height=19, width=27, scale=100):
    ab = np.ones((height, width), dtype="uint8")
    ac = ab.copy()
    masks = {r: dict(usable=ab.astype(bool), cloud=ab == 0, shadow=ab == 0, other=ab == 0)
             for r in "ABC"}
    grid = dict(crs="EPSG:32720", transform=[10, 0, 381920, 0, -10, 8943720],
                size=[width, height], pixel_size_m=10)
    report = dict(grid=grid, case_id="fixture", source_manifest_sha256="a" * 64,
                  method=dict(index="NDVI"), attribution="Synthetic",
                  frames={r: dict(acquired=f"202{n}-01-01", stac_id=r)
                          for n, r in enumerate("ABC", 3)}, **summarize(ab, ac, scale))
    return ab, ac, report, masks


class CellTests(unittest.TestCase):
    def test_odd_and_small_tiles_covered_once(self):
        for w, h in [(1, 1), (4, 2), (17, 13), (256, 256), (512, 512)]:
            visits = np.zeros((h, w), dtype="uint8")
            names = set()
            for name, (x, y, end_x, end_y) in windows(w, h):
                self.assertLess(x, end_x)
                self.assertLess(y, end_y)
                visits[y:end_y, x:end_x] += 1
                names.add(name)
            self.assertEqual(len(names), min(8, w) * min(8, h))
            self.assertTrue(np.all(visits == 1))

    def test_roundtrip_to_source_pixels(self):
        ab, ac, report, masks = example()
        collection = partition(ab, ac, report, masks)
        self.assertEqual(len(collection["features"]), 64)
        self.assertEqual(collection["observations"]["B"]["stac_id"], "B")
        grid = report["grid"]
        for feature in collection["features"]:
            geom = transform_geom("EPSG:4326", grid["crs"], feature["geometry"])
            restored = rasterize([geom], out_shape=ab.shape, transform=Affine(*grid["transform"]))
            x, y, end_x, end_y = feature["properties"]["window"]
            expected = np.zeros_like(ab)
            expected[y:end_y, x:end_x] = 1
            np.testing.assert_array_equal(restored, expected)

    def test_hidden_reasons_and_local_gate_survive_clear_tile(self):
        ab, ac, report, masks = example(16, 16)
        ac[:2, :2] = 255
        for key, position in [("cloud", (0, 0)), ("shadow", (0, 1)), ("other", (1, 0))]:
            masks["C"]["usable"][position] = False
            masks["C"][key][position] = True
        report.update(summarize(ab, ac, 100))
        self.assertEqual(report["metrics"]["imagery_state"], "eligible")
        cell = partition(ab, ac, report, masks)["features"][0]["properties"]
        self.assertEqual(cell["hidden_by"], dict(cloud=1, shadow=1, other=1, missing_spectrum=1))
        self.assertIsNone(cell["metrics"]["persistence"])
        self.assertIsNone(cell["observed_persistent_hectares"])
        self.assertEqual(cell["metrics"]["imagery_state"], "needs_clearer_imagery")

    def test_aggregate_raw_counts_instead_of_averaging_percentages(self):
        ab, ac, report, masks = example(8, 16)
        ab[0, 0] = 0
        ac[0, 1] = 0
        report.update(summarize(ab, ac, 100))
        local = partition(ab, ac, report, masks)["features"]
        self.assertEqual(local[0]["properties"]["metrics"]["persistence"], 0)
        self.assertEqual(local[0]["properties"]["observed_persistent_hectares"], 0)
        self.assertEqual(report["metrics"]["persistence"], 126 / 127)
        for key, count in report["raw_counts"].items():
            self.assertEqual(sum(f["properties"]["raw_counts"][key] for f in local), count)

    def test_unverified_scale_suppresses_geometry_and_area(self):
        ab, ac, report, masks = example(1, 1, None)
        cell = partition(ab, ac, report, masks)["features"][0]
        self.assertIsNone(cell["geometry"])
        self.assertIsNone(cell["properties"]["flagged_hectares"])
        self.assertIsNone(cell["properties"]["observed_persistent_hectares"])

    def test_mismatched_totals_or_visibility_stop_export(self):
        ab, ac, report, masks = example()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            partition(ab[:, :-1], ac, report, masks)
        masks["B"]["usable"][0, 0] = False
        with self.assertRaisesRegex(ValueError, "obscured"):
            partition(ab, ac, report, masks)
        masks["B"]["usable"][0, 0] = True
        report["raw_counts"]["visible"] -= 1
        with self.assertRaisesRegex(ValueError, "tile total"):
            partition(ab, ac, report, masks)

    def test_mask_partition_and_header_checks(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            frame = dict(assets={}, coverage={})
            for key in ("usable", "cloud", "shadow", "other"):
                name = key + ".png"
                Image.new("1", (2, 2), int(key == "usable")).save(folder / name)
                frame["assets"][key] = name
                frame["coverage"][key] = dict(pixels=4 if key == "usable" else 0)
            read_masks(folder, frame, [2, 2])
            with self.assertRaisesRegex(ValueError, "aligned"):
                read_masks(folder, frame, [1, 2])
            Image.new("1", (2, 2), 1).save(folder / "shadow.png")
            with self.assertRaisesRegex(ValueError, "totals"):
                read_masks(folder, frame, [2, 2])
            frame["coverage"]["shadow"]["pixels"] = 4
            with self.assertRaisesRegex(ValueError, "partition"):
                read_masks(folder, frame, [2, 2])

    def test_embedded_data_cannot_close_script(self):
        payload = {"attribution": "</script><em>synthetic</em>"}
        html = inspector(payload)
        self.assertNotIn(payload["attribution"], html)
        saved = html.split('id="cell-data">')[1].split("</script>")[0]
        self.assertEqual(json.loads(saved), payload)
