import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from imagery.demo import build
from imagery.evidence import measure, validate_sequence


def mask(n):
    image = Image.new("1", (10, 10))
    image.putdata([255] * n + [0] * (100 - n))
    return image


class EvidenceTests(unittest.TestCase):
    def test_coverage_boundaries(self):
        full = mask(100)
        for n, expected in [(69, "needs_clearer_imagery"), (70, "eligible")]:
            self.assertEqual(measure(full, mask(n), full, full, full)["state"], expected)
            self.assertEqual(measure(full, full, mask(n), full, full)["state"], expected)

    def test_hidden_pixels_do_not_count_as_recovery(self):
        m = measure(mask(100), mask(90), mask(45), mask(100), mask(100))
        self.assertEqual((m["flagged"], m["visible"], m["persistent"]), (90, 45, 45))
        self.assertEqual(m["persistence"], 1)
        self.assertEqual(m["state"], "needs_clearer_imagery")

    def test_missing_evidence(self):
        for i in range(5):
            args = [mask(100)] * 5
            args[i] = None
            result = measure(*args)
            self.assertIsNone(result["persistence"])
            self.assertEqual(result["state"], "needs_clearer_imagery")

    def test_no_initial_change_stays_open(self):
        m = measure(mask(100), mask(100), mask(100), mask(0), mask(0))
        self.assertEqual(m["state"], "open_review")
        self.assertIsNone(m["persistence"])

    def test_invalid_grid_or_date(self):
        with TemporaryDirectory() as root:
            frames = build(root)["frames"]
        for field, value in [("crs", "other"), ("transform", [10, 0, 1, 0, -10, 320]),
                             ("size", [32, 31])]:
            bad = deepcopy(frames)
            bad[2]["grid"] = dict(bad[2]["grid"], **{field: value})
            with self.assertRaises(ValueError):
                validate_sequence(bad)
        frames[1]["acquired"] = frames[0]["acquired"]
        with self.assertRaises(ValueError):
            validate_sequence(frames)
        with self.assertRaises(ValueError):
            measure(mask(100), Image.new("1", (9, 10)), None, None, None)

    def test_demo_package(self):
        with TemporaryDirectory() as root:
            for cloudy in (False, True):
                demo = build(root, cloudy)
                folder = Path(root) / demo["case_id"]
                self.assertEqual(json.loads((folder / "case.json").read_text()), demo)
                self.assertEqual(demo["source"], "simulated")
                data = demo["metrics"]
                self.assertEqual(data["persistence"], 0.9)
                self.assertEqual(data["visible"], 60 if cloudy else 90)
                self.assertEqual(data["state"], "needs_clearer_imagery" if cloudy else "eligible")
                files = list(demo["overlays"].values())
                for frame in demo["frames"]:
                    files.extend([frame["image"], frame["valid"]])
                for path in files:
                    with Image.open(folder / path) as img:
                        self.assertEqual(img.size, (32, 32))
                        img.verify()
