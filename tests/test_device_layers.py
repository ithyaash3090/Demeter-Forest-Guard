import copy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from scripts.check_device_layers import aligned, allowed, compare_png, origin_of, validate_series


class DeviceLayerTests(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(role=r, acquired=f"202{n}-07-12", stac_id=f"scene-{n}")
                       for n, r in enumerate("ABC", 3)]
        self.index = dict(case_id="BR051", frames=[])
        for frame in self.frames:
            stem = f"{frame['role']}-{frame['acquired']}"
            layers = dict(image=stem + ".png", cloud=stem + "-cloud.png")
            if frame["role"] != "A":
                layers["outline"] = stem + "-outline.png"
                layers["heatmap"] = stem + "-heatmap.png"
            self.index["frames"].append(dict(**frame, layers=layers, usable_fraction=1.0))

    def test_only_same_origin_reads(self):
        origin = origin_of("https://example.org/")
        self.assertTrue(allowed(origin, "GET", origin + "/evidence/BR051/previews.json"))
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            self.assertFalse(allowed(origin, method, origin + "/decision"))
        for foreign in ("https://example.org.bad", "http://example.org", "https://example.org:9000"):
            self.assertFalse(allowed(origin, "GET", foreign + "/tile"))
        for bad in ("http://example.org", "https://user@example.org", "https://example.org?q=1",
                    "file:///folder", "https://example.org/cases"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                origin_of(bad)

    def test_current_series_including_missing_c_heatmap(self):
        validate_series("BR051", self.frames, copy.deepcopy(self.index), self.index)
        del self.index["frames"][2]["layers"]["heatmap"]
        del self.index["frames"][2]["layers"]["outline"]
        with self.assertRaisesRegex(ValueError, "availability"):
            validate_series("BR051", self.frames, self.index, self.index)
        self.index["case_id"] = "para_hotspot_xingu"
        validate_series("para_hotspot_xingu", self.frames, self.index, self.index)

    def test_changed_scene_threshold_and_layer_inventory(self):
        for field, value in (("acquired", "2021-01-01"), ("stac_id", "different"),
                             ("threshold", 0.6), ("usable_fraction", 0.2), ("layers", {})):
            altered = copy.deepcopy(self.index)
            altered["frames"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_series("BR051", self.frames, altered, self.index)

    def test_bad_paths_even_if_both_manifests_agree(self):
        for name in ("../cloud.png", "B-2024-07-12-heatmap.png", "https://example.org/cloud.png"):
            self.index["frames"][0]["layers"]["cloud"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_series("BR051", self.frames, self.index, self.index)

    def test_cannot_silently_skip_acquisition(self):
        self.index["frames"].pop()
        with self.assertRaises(ValueError):
            validate_series("BR051", self.frames, self.index, self.index)

    def test_rendered_bounds(self):
        box = dict(x=1, y=3, width=280, height=280)
        self.assertTrue(aligned(box, dict(box, x=1.05)))
        for mismatch in (None, dict(box, x=2), dict(box, width=279), dict(box, height=0)):
            self.assertFalse(aligned(box, mismatch))

    def test_equivalent_encoding_and_explicit_diagnostic_capture(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "tile.png"
            tile = Image.new("RGB", (256, 256), "green")
            tile.save(path, compress_level=0)
            data = BytesIO()
            tile.save(data, "PNG", compress_level=9)
            result = compare_png(data.getvalue(), path)
            self.assertTrue(result["identical_pixels"])
            self.assertFalse(result["identical_bytes"])
            tile.putpixel((32, 32), (255, 0, 0))
            tile.save(path)
            with self.assertRaisesRegex(ValueError, "pixels"):
                compare_png(data.getvalue(), path)
            self.assertFalse(compare_png(data.getvalue(), path, record=True)["identical_pixels"])
            tile.resize((512, 512)).save(path)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                compare_png(data.getvalue(), path, record=True)
