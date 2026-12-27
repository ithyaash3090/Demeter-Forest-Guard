"""Exercise July display rendering separately from the raw science rasters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin

from scripts.july_rgb import CHANNELS, render_july
from scripts.stage_frontend_previews import hotspot_previews, stage_site


class JulyRenderingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "july_256"
        self.output = Path(tmp.name) / "evidence"
        self.frames = []
        self.paths = []
        observations = {}
        for n, role in enumerate("ABC", 3):
            folder = self.root / "sentinel2" / "BR051" / role
            folder.mkdir(parents=True)
            scene = f"S2B_20LLQ_202{n}0712_0_L2A"
            label = f"S2B_T20LLQ_202{n}0712T143817_L2A"
            day = f"202{n}-07-12"
            observations[role] = dict(stac_id=scene, index_scene_id=label, datetime=day)
            self.frames.append(dict(role=role, stac_id=label, acquired=day))
            # The vendor visual is identical across dates. Only the bands change.
            self.paths.append(folder / "visual_rgb.tif")
            self.write(self.paths[-1], scene, np.zeros((3, 8, 8), dtype="uint8"))
            self.write(folder / "SCL.tif", scene, np.full((1, 8, 8), 4, dtype="uint8"))
            for name, sample in zip(CHANNELS, (760, 662, 407)):
                data = np.zeros((1, 8, 8), dtype="uint16")
                data[0, 0, 0] = sample
                data[0, 0, 1] = 2500
                data[0, 0, 2] = 65535
                if role != "A":
                    data[0, 3, 4] = 2500
                self.write(folder / (name + ".tif"), scene, data)
            Image.new("RGB", (8, 8), "orange").save(folder / "visual_preview.png")
        manifest = dict(sites=[dict(site_id="BR051", observations=observations)])
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def write(self, path, scene, data):
        with rasterio.open(path, "w", driver="GTiff", width=8, height=8, dtype=data.dtype,
                           crs="EPSG:32720", transform=from_origin(381920, 8943720, 10, 10),
                           count=len(data)) as dst:
            dst.write(data)
            dst.update_tags(scene=scene, source=f"https://example.org/{scene}/{path.name[:3]}.tif")

    def stage(self, overlays=True):
        stage_site("BR051", dict(frames=self.frames), hotspot_previews(self.root), self.output,
                   overlays=overlays)
        return json.loads((self.output / "BR051/previews.json").read_text(encoding="utf-8"))["frames"]

    def test_exact_channel_order_gamma_clip_and_rounding(self):
        with render_july(self.paths[0], self.frames[0]) as image:
            self.assertEqual(image.getpixel((0, 0)), (115, 105, 76))
            self.assertEqual(image.getpixel((1, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((2, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((3, 0)), (0, 0, 0))

    def test_overlays_follow_displayed_rgb_and_restage_removes_obsolete_flags(self):
        frames = self.stage()
        folder = self.output / "BR051"
        self.assertEqual(frames[2]["followup"]["persistent"], 1)
        persistent = folder / frames[2]["layers"]["persistent"]
        with Image.open(persistent) as mask:
            self.assertEqual(mask.getbbox(), (4, 3, 5, 4))
        for band in CHANNELS:
            with rasterio.open(self.paths[2].with_name(band + ".tif"), "r+") as dst:
                data = dst.read(1)
                data[3, 4] = 0
                dst.write(data, 1)
        marker = folder / "notes.txt"
        marker.write_text("keep")
        updated = self.stage()
        self.assertEqual(updated[2]["followup"]["persistent"], 0)
        self.assertNotIn("persistent", updated[2]["layers"])
        self.assertFalse(persistent.exists())
        self.assertTrue(marker.is_file())
        self.assertTrue((folder / updated[2]["layers"]["below"]).is_file())

    def test_rgb_only_and_full_render_identically(self):
        filename = self.stage(False)[0]["layers"]["image"]
        preview = self.output / "BR051" / filename
        first = preview.read_bytes()
        self.stage()
        self.assertEqual(first, preview.read_bytes())
        with Image.open(preview) as image:
            self.assertEqual(image.getpixel((0, 0)), (115, 105, 76))

    def test_rejects_mislabeled_shifted_and_missing_sources(self):
        with self.assertRaisesRegex(ValueError, "index"):
            render_july(self.paths[0], self.frames[1])
        prior = self.stage()
        path = self.paths[2].with_name("B04_red.tif")
        with rasterio.open(path, "r+") as dst:
            dst.transform = from_origin(381930, 8943720, 10, 10)
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            self.stage()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.stage()
        current = json.loads((self.output / "BR051/previews.json").read_text(encoding="utf-8"))
        self.assertEqual(current["frames"], prior)
