import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.stage_frontend_previews import stage_site


class FrontendPreviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "public"
        self.site = {"frames": [
            {"role": role, "acquired": f"202{i}-07-01", "stac_id": f"scene-{role}"}
            for i, role in enumerate("ABC", 3)
        ]}
        self.candidates = {}
        for frame in self.site["frames"]:
            path = self.root / f"{frame['role']}.png"
            path.write_bytes(frame["role"].encode())
            self.candidates["BR051", frame["stac_id"]] = (frame["acquired"], path, (1, 2, 3))

    def test_staging_preserves_role_and_date(self):
        stage_site("BR051", self.site, self.candidates, self.output)
        folder = self.output / "BR051"
        manifest = json.loads((folder / "previews.json").read_text())
        self.assertEqual(manifest["case_id"], "BR051")
        self.assertEqual(manifest["frames"][2]["layers"]["image"], "C-2025-07-01.png")
        self.assertEqual((folder / "C-2025-07-01.png").read_bytes(), b"C")

    def test_staging_rejects_a_misaligned_or_mismatched_frame(self):
        date, path, grid = self.candidates["BR051", "scene-C"]
        with self.subTest("different footprint"):
            self.candidates["BR051", "scene-C"] = date, path, (3, 2, 1)
            with self.assertRaisesRegex(ValueError, "footprints"):
                stage_site("BR051", self.site, self.candidates, self.output)
        with self.subTest("different date"):
            self.candidates["BR051", "scene-C"] = "2024-01-01", path, grid
            with self.assertRaisesRegex(ValueError, "mismatched"):
                stage_site("BR051", self.site, self.candidates, self.output)
        self.assertFalse(self.output.exists())
