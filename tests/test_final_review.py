import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from imagery.final_review import CREDIT, HOST, SITES, check_run, verify_browser


class SignoffTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 27, 8, tzinfo=timezone.utc)
        cases = {s: [] for s in SITES}
        self.public = dict(origin=HOST, captured=self.now.isoformat(), cases=cases, differences={})
        self.ui = dict(origin=HOST, captured=self.now.isoformat(), views={"390": cases, "1280": cases})
        self.external = dict(origin=HOST, checked=self.now.isoformat(), runner="Linux", run="12",
                             credit=CREDIT, images=54, sites=5)

    def check(self):
        check_run(self.public, self.ui, self.external, self.now)

    def test_expiry_and_future(self):
        self.check()
        for offset in (-121, 1):
            self.ui["captured"] = (self.now + timedelta(minutes=offset)).isoformat()
            with self.assertRaisesRegex(ValueError, "stale"):
                self.check()

    def test_external_proof_required(self):
        for key, value in [("run", None), ("credit", ""), ("origin", "http://localhost"), ("images", 53)]:
            with self.assertRaises(ValueError):
                check_run(self.public, self.ui, {**self.external, key: value}, self.now)
        self.public["differences"] = {"BR051": ["A"]}
        with self.assertRaises(ValueError):
            self.check()

    def test_both_views_required(self):
        del self.ui["views"]["390"]
        with self.assertRaisesRegex(ValueError, "widths"):
            self.check()

    def test_recompute_screenshot_evidence_and_credit(self):
        frames = [dict(role=r, acquired=f"2026-01-0{i}", layers={"image": r}) for i, r in enumerate("ABC", 1)]
        rows = [dict(role=f["role"], date=f["acquired"], rgb=f["role"], credit=CREDIT + " · 2026") for f in frames]
        rows.append(rows[0].copy())
        frames[1]["layers"]["heatmap"] = "heat"
        rows[1].update(heatmap="heat", contrast=dict(visible=16384, pixels=16384, peak=50))
        hashes = {k: k for k in ("A", "B", "C", "heat")}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def verify():
                return verify_browser(root, "test", frames, rows, hashes)

            Image.new("RGB", (128, 128)).save(root / "test-B-rgb.png")
            heat = root / "test-B-heatmap.png"
            Image.new("RGB", (128, 128), (50, 0, 0)).save(heat)
            self.assertEqual(verify(), [1])
            rows[2]["credit"] = ""
            with self.assertRaisesRegex(ValueError, "attribution"):
                verify()
            rows[2]["credit"] = rows[0]["credit"]
            rows[1]["heatmap"] = "wrong"
            with self.assertRaisesRegex(ValueError, "different"):
                verify()
            rows[1]["heatmap"] = "heat"
            Image.new("RGB", (128, 128)).save(heat)
            with self.assertRaisesRegex(ValueError, "screenshot"):
                verify()
            rows[-1]["rgb"] = "C"
            with self.assertRaisesRegex(ValueError, "restored"):
                verify()
