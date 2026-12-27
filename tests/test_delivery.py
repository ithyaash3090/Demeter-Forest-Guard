import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import rasterio
from PIL import Image

from imagery.delivery import compare_raster, deliver, read_png, unpack, verify_frame
from imagery.phase3 import SITES, digest


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "sample.zip"

    def test_raster_replay_identifies_drift(self):
        original = self.root / "original.tif"
        delivered = self.root / "delivered.tif"
        for path in (original, delivered):
            with rasterio.open(path, "w", driver="GTiff", width=3, height=2, count=1,
                               crs="EPSG:32720", dtype="uint8", nodata=255,
                               transform=rasterio.Affine(10, 0, 381920, 0, -10, 8943720)) as dst:
                dst.write(np.zeros((2, 3), dtype="uint8"), 1)
        compare_raster(original, delivered)
        for change, message in (("pixel", "row 1, column 2"), ("mask", "mask"),
                                ("scene", "tags"), ("shift", "transform")):
            delivered.write_bytes(original.read_bytes())
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(delivered, "r+") as dst:
                if change == "pixel":
                    data = dst.read(1)
                    data[1, 2] = 1
                    dst.write(data, 1)
                elif change == "mask":
                    dst.write_mask(np.zeros((2, 3), dtype="uint8"))
                elif change == "scene":
                    dst.update_tags(scenes="another scene")
                else:
                    dst.transform *= rasterio.Affine.translation(1, 0)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                compare_raster(original, delivered)

    def make_zip(self, name="A/cloud.png", data=b"sample", extra=None):
        with ZipFile(self.archive, "w") as z:
            z.writestr(name, data)
            hashes = {name: hashlib.sha256(b"sample").hexdigest()}
            z.writestr("review.json", json.dumps(dict(sha256=hashes)))
            if extra:
                z.writestr(extra, b"extra")

    def test_exact_inventory_and_checksum(self):
        self.make_zip()
        out = self.root / "dest"
        with self.assertRaisesRegex(ValueError, "Archive checksum"):
            unpack(self.archive, "bad", out)
        unpack(self.archive, digest(self.archive), out)
        self.assertEqual((out / "A/cloud.png").read_bytes(), b"sample")
        self.make_zip(data=b"tampered")
        with self.assertRaisesRegex(ValueError, "Member digest"):
            unpack(self.archive, digest(self.archive), self.root / "bad")

    def test_reject_unlisted_ambiguous_or_external_assets(self):
        for options in (dict(extra="A/new.png"), dict(extra="a/CLOUD.png"),
                        dict(name="../escape"), dict(name="C:/temp.png")):
            self.make_zip(**options)
            with self.assertRaises(ValueError):
                unpack(self.archive, digest(self.archive), self.root / "dest")
        self.assertFalse((self.root / "escape").exists())

    def test_failure_on_last_case_publishes_nothing(self):
        source = self.root / "input"
        source.mkdir()
        (source / "inventory.json").write_text(json.dumps(dict.fromkeys(SITES)))
        out = self.root / "release"

        def stage(site, entry, folder, originals, target):
            target.mkdir(parents=True)
            if site == SITES[-1]:
                raise ValueError("bad last case")

        with patch("imagery.delivery.deliver_site", side_effect=stage):
            with self.assertRaisesRegex(ValueError, "last case"):
                deliver(source, self.root / "originals", out)
        self.assertFalse(out.exists())

    def test_dimensions_mode_and_existing_destination(self):
        path = self.root / "img.png"
        Image.new("RGB", (2, 3)).save(path)
        for size, mode in [([3, 2], "RGB"), ([2, 3], "RGBA")]:
            with self.assertRaisesRegex(ValueError, "layout"):
                read_png(path, size, mode)
        with self.assertRaisesRegex(ValueError, "fresh"):
            deliver(self.root, self.root, self.root / "out")

    def test_fully_obscured_c_requires_no_heatmap(self):
        keys = ["image", "valid", "usable", "cloud", "shadow", "other", "obscured", "outline"]
        assets = {key: {"path": f"C/{key}.png"} for key in keys}
        (self.root / "C").mkdir()
        coverage = {}
        for key in keys:
            mode = dict(image="RGB", valid="L", obscured="RGBA", outline="RGBA").get(key, "1")
            value = (255, 255, 255, 180) if key == "obscured" else int(key == "cloud")
            Image.new(mode, (2, 2), value).save(self.root / assets[key]["path"])
            coverage[key] = dict(pixels=4 if key == "cloud" else 0)
        Image.new("L", (2, 2), 255).save(self.root / "source-cloud.png")
        frame = dict(role="C", grid=dict(size=[2, 2]), provenance=dict(assets=assets, coverage=coverage))
        ref = dict(image="C/image.png", valid="C/valid.png", cloud_mask="source-cloud.png")
        args = (self.root, self.root, frame, ref, dict(observed_pixels=0), dict(outlines={"C": dict(pixels=0)}))
        verify_frame(*args)
        assets["heatmap"] = dict(path="C/decline.png")
        with self.assertRaisesRegex(ValueError, "layers"):
            verify_frame(*args)
        del assets["heatmap"]
        assets["image"]["path"] = "B/image.png"
        with self.assertRaisesRegex(ValueError, "Wrong acquisition"):
            verify_frame(*args)
