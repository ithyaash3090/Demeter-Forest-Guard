import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from imagery.phase3 import verified_copy, build


class PackageTests(unittest.TestCase):
    def test_wrong_date_digest_and_escape(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "source"
            folder.mkdir()
            dates = [{"acquired": f"202{i}-01-01"} for i in range(3)]
            entry = dict(longitude=1, latitude=1, frames=dates)
            case = dict(case_id="test", source_manifest_sha256="abc")
            file = folder / "case.json"
            file.write_text(json.dumps(case))
            report = dict(case, version=2, bbox_wgs84=[0, 0, 2, 2],
                          frames=dict(zip("ABC", dates)), sha256={"case.json": hashlib.sha256(file.read_bytes()).hexdigest()})

            def copy():
                (folder / "review.json").write_text(json.dumps(report))
                return verified_copy(folder, root / "dest", "test", entry)

            self.assertEqual(copy()[1], case)
            entry["frames"] = dates[::-1]
            with self.assertRaisesRegex(ValueError, "dates"):
                copy()
            entry["frames"] = dates
            report["sha256"]["../escape"] = "fake"
            with self.assertRaises(ValueError):
                copy()
            del report["sha256"]["../escape"]
            file.write_text("{}")
            with self.assertRaisesRegex(ValueError, "integrity"):
                copy()

    def test_never_overwrite_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "fresh output"):
                build(root, root / "output", root, {})
