import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.transform import from_origin

from imagery.align import BANDS
from imagery.provenance_report import identify, inspect_frame


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(role="B", acquired="2024-07-21", stac_id="S2A_T20LLQ_20240721T144218_L2A")
        self.obs = dict(B_alert=dict(stac_id="S2A_20LLQ_20240721_0_L2A", index_scene_id=self.frame["stac_id"],
                                     datetime="2024-07-21T14:45:26Z"))

    def test_label_time_remains_separate(self):
        _, record = identify(self.frame, self.obs)
        self.assertEqual(record["acquired_utc"], "2024-07-21T14:45:26Z")
        self.assertEqual(record["attribution"], "Contains modified Copernicus Sentinel data 2024")

    def test_reject_wrong_platform_or_date(self):
        for field, value in [("stac_id", "S2B_20LLQ_20240721_0_L2A"),
                             ("datetime", "2024-07-21T12:00:00"),
                             ("datetime", "2024-07-22T00:00:00Z")]:
            with self.assertRaises(ValueError):
                identify(self.frame, {"B_alert": {**self.obs["B_alert"], field: value}})

    def test_missing_and_ambiguous_rows(self):
        for rows in ({}, {**self.obs, "C_clear": self.obs["B_alert"]}):
            with self.assertRaises(ValueError):
                identify(self.frame, rows)

    def test_hashes_coverage_and_wrong_scene(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for kind, name in BANDS.items():
                dtype = "uint8" if kind in ("scl", "rgb") else "uint16"
                count = 3 if kind == "rgb" else 1
                with rasterio.open(folder / name, "w", driver="GTiff", width=3, height=1, count=count,
                                   dtype=dtype, crs="EPSG:32720", transform=from_origin(500000, 8000000, 10, 10)) as dst:
                    dst.write(np.array([[[4, 9, 3]]] * count, dtype=dtype))
            grid, entry = inspect_frame(folder, {"scene": "example"})
            self.assertEqual(entry["scl_pixels"], dict(usable=1, cloud=1, other=1))
            self.assertEqual(set(entry["sha256"]), set(BANDS.values()))
            with rasterio.open(folder / BANDS["red"], "r+") as dst:
                dst.update_tags(scene="other")
            with self.assertRaisesRegex(ValueError, "scene"):
                inspect_frame(folder, {"scene": "example"}, grid)
