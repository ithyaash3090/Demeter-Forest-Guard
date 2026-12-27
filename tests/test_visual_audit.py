import copy
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from imagery.layer_replay import registration
from imagery.visual_audit import checked_bytes, compare, gallery, inventory, SITES


def tile(shift=0, edge=False, size=64, visible=True):
    image = Image.new("RGB", (size, size), (20, 55, 37))
    if visible:
        ImageDraw.Draw(image).rectangle((20 + shift, 20, 35 + shift, 35), outline="yellow")
    if edge:
        image.putpixel((1, 1), (255, 255, 255))
    data = BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


class VisualAuditTests(unittest.TestCase):
    def setUp(self):
        self.site = "BR051"
        self.manifest = dict(case_id=self.site, frames=[])
        self.rows = []
        for n, role in enumerate("ABC", 3):
            day = f"202{n}-07-12"
            stem = f"{role}-{day}"
            layers = dict(image=stem + ".png", cloud=stem + "-cloud.png")
            self.manifest["frames"].append(dict(role=role, acquired=day, layers=layers))
            for layer, name in layers.items():
                self.rows.append(dict(role=role, date=day, layer=layer, file=name))

    def test_rounded_corners_do_not_obscure_interior_shift(self):
        self.assertEqual(compare(tile(), tile(edge=True))["changed"], 0)
        result = compare(tile(), tile(shift=1, edge=True))
        self.assertGreater(result["changed"], 0)
        self.assertEqual(result["bounds"], [20, 20, 36, 35])

    def test_missing_outline(self):
        result = compare(tile(), tile(visible=False))
        self.assertEqual(result["changed"], 60)
        self.assertGreater(result["peak"], 100)

    def test_brightness_is_not_translation(self):
        source = np.random.default_rng(17).integers(0, 100, (128, 128))
        result = registration(source, source * 2 + 30)
        self.assertFalse(result["identical_luminance"])
        self.assertEqual(result["offset_row_col"], [0, 0])
        for axis in (0, 1):
            for shift in (-1, 1):
                with self.assertRaisesRegex(ValueError, "shifted"):
                    registration(source, np.roll(source, shift, axis))

    def test_registration_requires_spatial_information(self):
        blank = np.zeros((32, 32))
        with self.assertRaisesRegex(ValueError, "texture"):
            registration(blank, blank)
        with self.assertRaisesRegex(ValueError, "grids"):
            registration(blank, blank[:4])

    def test_wrong_dimensions_fail(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            compare(tile(), tile(size=65))

    def test_capture_integrity(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "frame.png"
            path.write_bytes(tile())
            digest = hashlib.sha256(tile()).hexdigest()
            self.assertEqual(checked_bytes(path, digest), tile())
            path.write_bytes(tile(shift=1))
            with self.assertRaisesRegex(ValueError, "Digest"):
                checked_bytes(path, digest)

    def test_no_silent_omissions_or_duplicate_capture(self):
        self.assertEqual(len(list(inventory(self.site, self.rows, self.manifest))), 6)
        for bad in (self.rows[:-1], self.rows + self.rows[:1], self.rows[:-1] + self.rows[:1]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                list(inventory(self.site, bad, self.manifest))

    def test_calendar_and_layer_identity(self):
        for key in ("role", "date", "layer"):
            rows = copy.deepcopy(self.rows)
            rows[1][key] = "wrong"
            with self.assertRaisesRegex(ValueError, "identity"):
                list(inventory(self.site, rows, self.manifest))
        self.manifest["frames"][0]["layers"]["image"] = "../outside.png"
        with self.assertRaisesRegex(ValueError, "asset"):
            list(inventory(self.site, self.rows, self.manifest))

    def test_html_escapes_origin_and_flags_mismatch(self):
        cases = {site: [] for site in SITES}
        cases[self.site] = [dict(**self.rows[0], **compare(tile(), tile(shift=1)))]
        html = gallery(dict(origin="<script>", browser="chromium", width=390, passed=0,
                            total=1, cases=cases))
        self.assertNotIn("<script>", html)
        self.assertIn("Review before sign-off", html)
        self.assertIn("capture-A-2023-07-12.png", html)
