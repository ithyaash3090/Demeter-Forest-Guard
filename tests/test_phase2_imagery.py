"""Synthetic rasters for scale, coverage and packaging regression tests."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import rasterio

from imagery.align import BANDS
from imagery.area import hectares, verified_pixel_area
from imagery.phase1 import run as phase1
from imagery.phase2 import run, summarize


def fixture(root):
    observations = {}
    for year, role in enumerate(("A_before", "B_alert", "C_clear"), 2023):
        folder = root / "sentinel2" / "TEST" / role
        folder.mkdir(parents=True)
        observations[role] = dict(datetime=f"{year}-07-12T14:45:00Z",
                                  stac_id=f"S2A_20LLQ_{year}0712_0_L2A")
        for key, name in BANDS.items():
            dtype = "uint8" if key in ("rgb", "scl") else "uint16"
            count = 3 if key == "rgb" else 1
            pixels = np.full((count, 2, 4), 4, dtype=dtype)
            if key == "nir" and role == "A_before":
                pixels[:] = 16
            if key == "scl" and role == "C_clear":
                pixels[:, 0] = [3, 9, 8, 10]
            with rasterio.open(folder / name, "w", driver="GTiff", dtype=dtype,
                               height=2, width=4, count=count, crs="EPSG:32720",
                               transform=rasterio.Affine(10, 0, 380000, 0, -10, 8900000)) as dst:
                dst.write(pixels)
    catalog = {"sites": [{"site_id": "TEST", "observations": observations}]}
    (root / "manifest.json").write_text(json.dumps(catalog))
    phase1("TEST", root, root / "results")
    return root / "results/TEST/clear"


class SummaryTests(unittest.TestCase):
    def test_cutoffs_for_initial_and_followup_separately(self):
        all_changed = np.ones((10, 10), dtype="uint8")
        for n, expected in [(69, "needs_clearer_imagery"), (70, "eligible")]:
            partly_hidden = all_changed.copy()
            partly_hidden.flat[n:] = 255
            for a, b in [(partly_hidden, all_changed), (all_changed, partly_hidden)]:
                result = summarize(a, b, 100)
                self.assertEqual(result["metrics"]["imagery_state"], expected)
                self.assertEqual(result["metrics"]["persistence"], 1)

    def test_missing_cloudy_and_empty(self):
        full = np.ones((2, 3), dtype="uint8")
        for c in (None, full * 255):
            result = summarize(full, c, 100)
            self.assertIsNone(result["metrics"]["persistence"])
            self.assertIsNone(result["observed_persistent_hectares"])
            self.assertEqual(result["metrics"]["imagery_state"], "needs_clearer_imagery")
        self.assertEqual(summarize(full, full * 0, 100)["observed_persistent_hectares"], 0)
        empty = summarize(full * 0, full, None)
        self.assertEqual(empty["metrics"]["imagery_state"], "open_review")
        self.assertIsNone(empty["flagged_hectares"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            summarize(np.array([[2]]), None, None)
        with self.assertRaises(ValueError):
            summarize(np.ones((2, 3)), np.ones((1, 3)), 100)
        for count, area in [(True, 100), (-1, 100), (None, 100), (7, None), (7, 10)]:
            self.assertIsNone(hectares(count, area))


class AreaTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = fixture(self.root)
        self.case = json.loads((self.folder / "case.json").read_text())

    def test_scale_requires_supporting_metadata_and_real_files(self):
        case = self.case
        self.assertEqual(verified_pixel_area(case, self.folder), 100)
        wrong_zone = dict(case["frames"][0], stac_id="S2A_21LLQ_20230712_0_L2A")
        self.assertIsNone(verified_pixel_area(dict(case, frames=[wrong_zone, *case["frames"][1:]]),
                                              self.folder))
        for updates in (dict(simulated=True), dict(source="simulated"), dict(bbox_wgs84=None),
                        dict(bbox_wgs84=[-1, -1, 1, 1]), dict(sha256={})):
            self.assertIsNone(verified_pixel_area(dict(case, **updates), self.folder))
        for change in (dict(crs="EPSG:4326"), dict(crs="EPSG:32721"), dict(pixel_size_m=30),
                       dict(transform=[10, 1, 380000, 0, -10, 8900000])):
            frames = [dict(f, grid=dict(f["grid"], **change)) for f in case["frames"]]
            self.assertIsNone(verified_pixel_area(dict(case, frames=frames), self.folder))
        (self.folder / case["frames"][0]["red"]).write_bytes(b"changed")
        self.assertIsNone(verified_pixel_area(case, self.folder))

    @unittest.skipUnless(all(find_spec(f"imagery.{mod}") for mod in ("ndvi", "visibility", "outlines")),
                         "Requires the other three imagery PRs")
    def test_bundle_end_to_end(self):
        out = self.root / "review"
        result = run(self.folder, out)
        self.assertEqual(result["metrics"]["coverage_followup"], .5)
        self.assertEqual(result["metrics"]["persistence"], 1)
        self.assertEqual(result["metrics"]["imagery_state"], "needs_clearer_imagery")
        self.assertEqual(result["observed_persistent_hectares"], .04)
        self.assertEqual(result["outlines"]["C"]["pixels"], 4)
        self.assertEqual(result["spectral"]["candidate_AC"]["unknown_pixels"], 4)
        self.assertEqual(result["spectral"]["candidate_AB"]["flagged_pixels"], 8)
        self.assertEqual(result["frames"]["C"]["coverage"]["shadow"]["pixels"], 1)
        with ZipFile(out / "review.zip") as archive:
            cells = json.loads(archive.read(result["cells"]["path"]))
            self.assertEqual(len(cells["features"]), 8)
            self.assertEqual(cells["source_manifest_sha256"], result["source_manifest_sha256"])
            self.assertEqual(cells["features"][0]["properties"]["hidden_by"]["shadow"], 1)
            self.assertIn(b"inspector.js", archive.read("index.html"))
            self.assertIn("inspector.js", result["sha256"])
            self.assertEqual(set(archive.namelist()), {*result["sha256"], "review.json"})
            for name, digest in result["sha256"].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
        with self.assertRaises(FileExistsError):
            run(self.folder, out)
        self.case["bbox_wgs84"] = [0, 0, 1, 1]
        (self.folder / "case.json").write_text(json.dumps(self.case))
        uncertain = run(self.folder, self.root / "uncertain")
        self.assertIsNone(uncertain["observed_persistent_hectares"])
        self.assertIsNone(uncertain["flagged_hectares"])
        cells = json.loads((self.root / "uncertain/cells.geojson").read_text())
        self.assertTrue(all(f["geometry"] is None for f in cells["features"]))
