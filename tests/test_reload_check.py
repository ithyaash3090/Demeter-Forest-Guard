import copy
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.exports import _render_asset_manifest
from backend.models import CaseDetailResponse
from imagery.reload_check import bounds, checked_save, html_manifest, snapshot, spatial_record, verify_record


class ReloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "qa.db"
        self.url = "/api/cases/BR021"
        with self.client() as client:
            self.initial = client.get(self.url).raise_for_status().json()

    def client(self):
        return TestClient(create_app(db_path=self.db, imagery_dir=self.root / "images"))

    def test_two_decisions_and_restarted_app_match_both_exports(self):
        expected = spatial_record(self.initial)
        saved = []
        for action in ("monitor", "request_imagery"):
            with self.client() as client:
                data = dict(action=action, reviewer="SIM", reason="Test overlay identity")
                saved.append(client.post(self.url + "/decision", json=data).raise_for_status().json())
        with self.client() as client:
            current = client.get(self.url).raise_for_status().json()
            report = client.get(self.url + "/export").raise_for_status().json()
            doc = client.get(self.url + "/export?format=html").raise_for_status().text
        self.assertEqual(current["decisions"], saved)
        self.assertEqual(report["decision_history"], saved)
        self.assertEqual(spatial_record(current), expected)
        self.assertEqual(spatial_record(report["case"]), expected)
        self.assertEqual(html_manifest(doc), expected)

    def test_racing_reviewers_preserve_first_receipt(self):
        expected = spatial_record(self.initial)
        extent = bounds(expected["frames"][0]["grid"])
        request = dict(action="monitor", reviewer="SIM", reason="Original evidence retained",
                       expected_version=expected["version"], expected_last_decision_id=0)
        with self.client() as client:
            receipt = checked_save(client, self.url, request, [], expected, extent)
        with self.client() as client:
            report = client.get(self.url + "/export").raise_for_status().json()
            self.assertEqual(report["decision_history"], [receipt])

    def test_escape_path_without_losing_text(self):
        case = CaseDetailResponse.model_validate(self.initial)
        case.overlays.outline = "</pre><script>alert(1)</script>&.png"
        doc = _render_asset_manifest(case)
        self.assertNotIn("<script>", doc)
        self.assertEqual(html_manifest(doc)["overlays"]["outline"], case.overlays.outline)

    def test_path_shift_version_or_transform_drift(self):
        grid = dict(size=[256, 256], transform=[10, 0, 381920, 0, -10, 8943720],
                    crs="EPSG:32720", pixel_size_m=10)
        case = dict(case_id="fixture", version=2, overlays=dict(outline="B/outline.png"),
                    frames=[dict(role=r, grid=grid, image=f"{r}/image.png", valid=f"{r}/valid.png",
                                 acquired=f"202{year}-07-12") for year, r in enumerate("ABC", 3)])
        expected = spatial_record(case)
        extent = bounds(grid)
        verify_record(expected, case, extent)
        for section, field, value in [("overlays", "outline", "C/outline.png"),
                                      ("frames", "image", "B/image.png"),
                                      ("frames", "acquired", "2023-07-13")]:
            altered = copy.deepcopy(case)
            record = altered[section] if section == "overlays" else altered[section][0]
            record[field] = value
            with self.assertRaises(ValueError):
                verify_record(expected, altered, extent)
        with self.assertRaises(ValueError):
            verify_record(expected, dict(case, version=3), extent)
        case["frames"][0]["grid"]["transform"][2] += 10
        with self.assertRaisesRegex(ValueError, "bounds"):
            verify_record(spatial_record(case), case, extent)

    def test_reject_replaced_overlay_and_external_path(self):
        path = self.root / "mask.png"
        path.write_bytes(b"original")
        case = dict(frames=[], overlays=dict(outline=path.name), layer_index=dict(frames={}))
        report = dict(sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(snapshot(self.root, case, report), report["sha256"])
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "altered"):
            snapshot(self.root, case, report)
        case["overlays"]["outline"] = "../mask.png"
        with self.assertRaises(ValueError):
            snapshot(self.root, case, report)
