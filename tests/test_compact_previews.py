import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from scripts.compact_previews import compact, compact_set, indexed
from scripts.preview_release import inspect_assets


class CompactPreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "B-2026-01-01-cloud.png"

    def test_partial_alpha_and_invisible_colours_round_trip(self):
        original = Image.new("RGBA", (128, 128), (30, 80, 110, 0))
        original.putpixel((2, 4), (30, 80, 110, 185))
        original.putpixel((2, 5), (250, 120, 100, 0))
        original.save(self.path, compress_level=0)
        before, after = compact_set(self.root)
        self.assertLess(after, before)
        with Image.open(self.path) as packed:
            self.assertEqual(original.tobytes(), packed.convert("RGBA").tobytes())
        manifest = dict(frames=[dict(role="B", acquired="2026-01-01", layers=dict(cloud=self.path.name))])
        self.assertIn(self.path.name, inspect_assets(self.root, manifest))
        self.assertEqual(compact(self.path), (after, after))

    def test_palette_boundary_preserves_every_sample(self):
        image = Image.new("RGBA", (257, 1))
        for x in range(256):
            image.putpixel((x, 0), (x, 0, 0, x))
        self.assertIsNotNone(indexed(image))
        image.putpixel((256, 0), (0, 1, 0, 255))
        self.assertIsNone(indexed(image))
        image.save(self.path)
        before, after = compact(self.path)
        self.assertLessEqual(after, before)
        with Image.open(self.path) as decoded:
            self.assertEqual(image.tobytes(), decoded.tobytes())

    def test_metadata_and_source_rasters_stay_intact(self):
        meta = PngInfo()
        meta.add_text("scene", "keep")
        Image.new("RGB", (64, 64)).save(self.path, pnginfo=meta, compress_level=0)
        (self.root / "raw.tif").write_bytes(b"unchanged")
        original = self.path.read_bytes()
        compact_set(self.root)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual((self.root / "raw.tif").read_bytes(), b"unchanged")

    def test_wrong_format_is_rejected(self):
        Image.new("RGB", (8, 8)).save(self.path, format="JPEG")
        with self.assertRaises(ValueError):
            compact(self.path)
