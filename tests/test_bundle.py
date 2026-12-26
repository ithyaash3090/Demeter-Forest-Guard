import hashlib
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from imagery.bundle import LAYERS, package


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "case"
        self.folder.mkdir()
        frames = []
        for year, role in enumerate("ABC", 2023):
            frame = dict(role=role, stac_id=f"TEST-{role}", acquired=f"{year}-07-01", valid_fraction=1, cloud_fraction=0,
                         grid=dict(crs="EPSG:32722", transform=[10, 0, 0, 0, -10, 20], size=[2, 2]))
            for key in LAYERS:
                frame[key] = f"{role}-{key}.png"
                Image.new("L", (2, 2), 255 if key == "valid" else 0).save(self.folder / frame[key])
            frames.append(frame)
        case = dict(case_id="sample", source="simulated", version=1, frames=frames, overlays={f["role"]: f["cloud"] for f in frames})
        (self.folder / "previews.json").write_text(json.dumps(case))

    def test_archive(self):
        with zipfile.ZipFile(package(self.folder)) as archive:
            manifest = json.loads(archive.read("case.json"))
            self.assertEqual(len(archive.namelist()), 32)
            self.assertEqual(archive.read("index.html").count(b"<img "), 9)
            for name, digest in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)

    def test_inconsistent_mask(self):
        Image.new("L", (2, 2), 0).save(self.folder / "B-valid.png")
        with self.assertRaises(ValueError):
            package(self.folder)

    def test_missing_file(self):
        (self.folder / "C-image.png").unlink()
        with self.assertRaises(FileNotFoundError):
            package(self.folder)

    def test_report_handoff_does_not_invent_followup_or_edit_source(self):
        from imagery.handoff import handoff
        package(self.folder)
        original = (self.folder / "case.json").read_bytes()
        case = handoff(self.folder, "SIM-TEST", "2024-08-01")
        self.assertEqual(case["metrics"]["coverage_ab"], 1)
        self.assertIsNone(case["metrics"]["persistence"])
        self.assertEqual(case["metrics"]["state"], "needs_clearer_imagery")
        self.assertEqual((self.folder / "case.json").read_bytes(), original)
        with self.assertRaises(ValueError):
            handoff(self.folder, "", "2024-08-01")
        with self.assertRaises(ValueError):
            handoff(self.folder, "SIM-TEST", "2024-07-01")

    def test_repeatable_zip_and_reject_bad_overlays(self):
        import os
        archive = package(self.folder)
        original = archive.read_bytes()
        os.utime(self.folder / "A-valid.png", (1700000000, 1700000000))
        self.assertEqual(package(self.folder).read_bytes(), original)
        path = self.folder / "previews.json"
        case = json.loads(path.read_text())
        case["overlays"]["B"] = case["frames"][0]["cloud"]
        path.write_text(json.dumps(case))
        with self.assertRaisesRegex(ValueError, "overlay"):
            package(self.folder)
        self.assertEqual(archive.read_bytes(), original)

    def test_class_map_and_untrusted_labels(self):
        path = self.folder / "previews.json"
        case = json.loads(path.read_text())
        case["case_id"] = "<unexpected>"
        for frame in case["frames"]:
            frame["classification"] = frame["role"] + "-classes.png"
            Image.new("RGB", (2, 2)).save(self.folder / frame["classification"])
        path.write_text(json.dumps(case))
        with zipfile.ZipFile(package(self.folder)) as archive:
            html = archive.read("index.html")
            self.assertNotIn(b"<unexpected>", html)
            self.assertIn(b"Scene classes", html)
            self.assertEqual(len(archive.namelist()), 35)

    def test_layer_cannot_escape_folder(self):
        path = self.folder / "previews.json"
        case = json.loads(path.read_text())
        case["frames"][0]["image"] = "../outside.png"
        path.write_text(json.dumps(case))
        with self.assertRaisesRegex(ValueError, "Invalid bundle path"):
            package(self.folder)
