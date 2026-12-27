import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from scripts.frontend_layers import read_frame
from scripts.preview_release import publish


class PreviewReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.pending = self.folder / "pending"
        self.pending.mkdir()
        self.name = "A-2025-01-01.png"
        self.index = dict(frames=[dict(role="A", acquired="2025-01-01", layers=dict(image=self.name))])
        Image.new("RGB", (4, 4), "red").save(self.pending / self.name)
        (self.folder / self.name).write_bytes(b"previous")
        self.stale = self.folder / "B-2026-01-01-heatmap.png"
        self.stale.write_bytes(b"old")

    def test_refresh_preserves_verified_validity_and_rejects_replacement(self):
        valid = self.folder / "A-2025-01-01-valid.png"
        valid.write_bytes(b"original")
        expected = hashlib.sha256(valid.read_bytes()).hexdigest()
        self.index["sha256"] = {valid.name: expected}
        publish(self.pending, self.folder, self.index)
        self.assertEqual(self.index["sha256"][valid.name], expected)
        valid.write_bytes(b"changed")
        Image.new("RGB", (4, 4), "red").save(self.pending / self.name)
        with self.assertRaisesRegex(ValueError, "Stale archived validity"):
            publish(self.pending, self.folder, self.index)

    def test_orphan_cleanup_keeps_external_assets(self):
        for suffix in ("outline", "cloud", "fire", "obscured"):
            (self.folder / f"C-2026-01-02-{suffix}.png").touch()
        keep = self.folder / "A-2025-01-01-valid.png"
        keep.touch()
        publish(self.pending, self.folder, self.index)
        self.assertEqual(set(self.folder.glob("*.png")), {keep, self.folder / self.name})
        saved = json.loads((self.folder / "previews.json").read_text())
        self.assertEqual(saved["sha256"], {self.name: hashlib.sha256(
            (self.folder / self.name).read_bytes()).hexdigest()})

    def test_manifest_failure_restores_previous_files(self):
        replace = Path.replace

        def interrupt(path, target):
            if path == self.pending / "previews.json":
                raise PermissionError("locked manifest")
            return replace(path, target)

        with patch.object(Path, "replace", interrupt), self.assertRaises(PermissionError):
            publish(self.pending, self.folder, self.index)
        self.assertEqual(self.stale.read_bytes(), b"old")
        self.assertEqual((self.folder / self.name).read_bytes(), b"previous")

    def test_misaligned_overlay_never_published(self):
        cloud = "A-2025-01-01-cloud.png"
        self.index["frames"][0]["layers"]["cloud"] = cloud
        Image.new("RGBA", (4, 3)).save(self.pending / cloud)
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            publish(self.pending, self.folder, self.index)
        self.assertTrue(self.stale.exists())

    def test_externally_masked_classes_are_neither_usable_nor_cloud(self):
        rgb = self.folder / "visual_rgb.tif"
        with rasterio.open(rgb, "w", driver="GTiff", width=4, height=4, count=3,
                           dtype="uint8", crs="EPSG:32621", transform=from_origin(500000, 2000, 10, 10)) as dst:
            dst.write(np.ones((3, 4, 4), dtype=np.uint8))
        with rasterio.open(self.folder / "SCL.tif", "w", driver="GTiff", width=2, height=2, count=1,
                           dtype="uint8", crs="EPSG:32621", transform=from_origin(500000, 2000, 20, 20)) as dst:
            dst.write(np.array([[4, 9], [4, 9]], dtype=np.uint8), 1)
            dst.write_mask(np.array([[0, 0], [255, 255]], dtype=np.uint8))
        _, valid, clouds, _ = read_frame(rgb)
        self.assertFalse((valid | clouds)[:2].any())
        self.assertTrue(valid[2:, :2].all())
        self.assertTrue(clouds[2:, 2:].all())
