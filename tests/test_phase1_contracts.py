"""Cross-module Phase 1 integration tests for shared IDs, dates, and source labels."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.contracts import (
    EXPECTED_DEMO_CASE_IDS,
    EXPECTED_SITE_IDS,
    validate_frontend_sites_alignment,
    validate_imagery_manifest_alignment,
)
from backend.db import get_connection, init_db, upsert_case
from imagery.demo import build as build_demo_case

SITES_JSON_PATH = Path(__file__).resolve().parents[1] / "frontend" / "src" / "sites.json"


class Phase1CrossModuleContractTests(unittest.TestCase):
    def test_imagery_demo_and_backend_preserve_shared_ids_dates_and_raw_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manifests = {
                case_id: build_demo_case(tmp_path / "imagery", cloudy=(case_id == "SIM-CLOUD"))
                for case_id in EXPECTED_DEMO_CASE_IDS
            }
            for manifest in manifests.values():
                validate_imagery_manifest_alignment(manifest)

            client = TestClient(
                create_app(db_path=tmp_path / "demeter.sqlite3", imagery_dir=tmp_path / "imagery")
            )
            listing = client.get("/api/cases")
            self.assertEqual(listing.status_code, 200)
            listed = listing.json()
            self.assertIn("SIM-CLEAR", {c["case_id"] for c in listed["ranked"]})
            self.assertIn("SIM-CLOUD", {c["case_id"] for c in listed["needs_clearer_imagery"]})

            for case_id, manifest in manifests.items():
                detail = client.get(f"/api/cases/{case_id}").json()
                self.assertEqual(detail["case_id"], manifest["case_id"])
                self.assertEqual(detail["source"], manifest["source"])
                self.assertEqual(detail["version"], manifest["version"])
                self.assertEqual(detail["alert_date"], manifest["alert_date"])
                self.assertEqual(detail["hectares"], manifest["hectares"])
                self.assertEqual(detail["metrics"], manifest["metrics"])
                self.assertEqual(
                    [(f["role"], f["acquired"], f["image"], f["valid"]) for f in detail["frames"]],
                    [(f["role"], f["acquired"], f["image"], f["valid"]) for f in manifest["frames"]],
                )

    def test_frontend_sites_json_aligns_with_backend_cases(self) -> None:
        sites_index = json.loads(SITES_JSON_PATH.read_text(encoding="utf-8"))
        validate_frontend_sites_alignment(sites_index)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            client = TestClient(
                create_app(db_path=tmp_path / "demeter.sqlite3", imagery_dir=tmp_path / "imagery")
            )
            for site_id in EXPECTED_SITE_IDS:
                site = sites_index[site_id]
                resp = client.get(f"/api/cases/{site_id}")
                self.assertEqual(resp.status_code, 200)
                detail = resp.json()
                self.assertEqual(detail["case_id"], site["case_id"])
                self.assertEqual(detail["source"], "simulated-seed")
                self.assertAlmostEqual(detail["latitude"], site["latitude"], places=6)
                self.assertAlmostEqual(detail["longitude"], site["longitude"], places=6)
                self.assertEqual(
                    [(f["role"], f["acquired"], f["stac_id"]) for f in detail["frames"]],
                    [(f["role"], f["acquired"], f["stac_id"]) for f in site["frames"]],
                )
                frame_dates = {f["acquired"] for f in detail["frames"]}
                self.assertNotIn(detail["alert_date"], frame_dates)

    def test_empty_initial_mask_goes_to_open_review_and_is_never_auto_dismissed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            init_db(db_path)
            with get_connection(db_path) as conn:
                upsert_case(
                    conn,
                    {
                        "case_id": "SIM-EMPTY-MASK",
                        "site_id": "SIM-EMPTY-MASK",
                        "title": "Usable imagery with empty initial mask",
                        "source": "simulated",
                        "source_id": "SIM-EMPTY-01",
                        "version": 1,
                        "alert_date": "2024-07-05",
                        "metrics": {
                            "coverage_ab": 0.95,
                            "coverage_followup": None,
                            "persistence": None,
                            "flagged": 0,
                            "visible": None,
                            "persistent": None,
                            "state": "open_review",
                        },
                        "frames": [],
                    },
                )

            client = TestClient(create_app(db_path=db_path, seed_on_startup=False))
            listing = client.get("/api/cases").json()
            self.assertEqual([c["case_id"] for c in listing["open_review"]], ["SIM-EMPTY-MASK"])
            self.assertEqual(listing["ranked"], [])
            detail = client.get("/api/cases/SIM-EMPTY-MASK").json()
            self.assertEqual(detail["decisions"], [])


if __name__ == "__main__":
    unittest.main()
