"""Phase 3 checkpoint integration tests: cloudy gating, duplicate pins, and dismissal preservation."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.clustering import AlertPoint, group_alerts_dbscan
from backend.db import get_connection, init_db, upsert_case


def _three_frames() -> list[dict]:
    grid = {
        "crs": "EPSG:32722",
        "size": [256, 256],
        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
        "pixel_size_m": 10.0,
    }
    return [
        {"role": "A", "acquired": "2024-07-01", "grid": dict(grid), "image": "A.png", "valid": "A-valid.png"},
        {"role": "B", "acquired": "2024-08-01", "grid": dict(grid), "image": "B.png", "valid": "B-valid.png"},
        {"role": "C", "acquired": "2024-09-01", "grid": dict(grid), "image": "C.png", "valid": "C-valid.png"},
    ]


class Phase3CheckpointTests(unittest.TestCase):
    def test_cloudy_cases_stay_unranked_and_unscored(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            init_db(db_path)

            with get_connection(db_path) as conn:
                upsert_case(
                    conn,
                    {
                        "case_id": "CLOUD-BOUNDARY-699",
                        "title": "Follow-up at 69.9% visibility",
                        "source": "simulated",
                        "source_id": "CLD-699",
                        "version": 1,
                        "alert_date": "2024-08-05",
                        "priority_score": 99.0,
                        "metrics": {
                            "coverage_ab": 0.98,
                            "coverage_followup": 0.699,
                            "persistence": 0.95,
                            "flagged": 1000,
                            "visible": 699,
                            "persistent": 664,
                            "state": "eligible",
                        },
                        "frames": _three_frames(),
                    },
                )
                upsert_case(
                    conn,
                    {
                        "case_id": "CLOUD-TILE-AB-65",
                        "title": "Baseline/alert tile at 65% usable coverage",
                        "source": "simulated",
                        "source_id": "CLD-AB-65",
                        "version": 1,
                        "alert_date": "2024-08-05",
                        "priority_score": 95.0,
                        "metrics": {
                            "coverage_ab": 0.65,
                            "coverage_followup": 0.95,
                            "persistence": 0.90,
                            "flagged": 100,
                            "visible": 95,
                            "persistent": 85,
                            "state": "eligible",
                        },
                        "frames": _three_frames(),
                    },
                )

            client = TestClient(create_app(db_path=db_path, imagery_dir=tmp_path / "imagery"))
            listing = client.get("/api/cases").json()
            self.assertEqual(listing["ranked"], [])
            held = {c["case_id"]: c for c in listing["needs_clearer_imagery"]}
            self.assertEqual(set(held), {"CLOUD-BOUNDARY-699", "CLOUD-TILE-AB-65"})
            for item in held.values():
                self.assertIsNone(item["priority_score"])
                self.assertIsNone(item["raw_priority_points"])

    def test_duplicate_same_day_pins_do_not_inflate_priority(self) -> None:
        single = [AlertPoint("PIN-SOLO", "GFW", "2024-08-10", -6.9194, -52.8465, 200)]
        same_day_dups = [
            AlertPoint(f"PIN-DUP-{i}", "GFW", "2024-08-10", -6.9194 - i * 0.0001, -52.8465, 40)
            for i in range(5)
        ]
        two_dates = [
            AlertPoint("PIN-D1", "GFW", "2024-08-10", -6.9194, -52.8465, 100),
            AlertPoint("PIN-D2", "GFW", "2024-08-16", -6.9212, -52.8465, 100),
        ]

        c_single = group_alerts_dbscan(single)[0]
        c_dups = group_alerts_dbscan(same_day_dups)[0]
        c_two = group_alerts_dbscan(two_dates)[0]

        self.assertEqual(c_single.distinct_date_count, 1)
        self.assertEqual(c_dups.distinct_date_count, 1)
        self.assertEqual(c_two.distinct_date_count, 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            init_db(db_path)

            base_metrics = {
                "coverage_ab": 0.96,
                "coverage_followup": 0.90,
                "persistence": 0.85,
                "flagged": 200,
                "visible": 180,
                "persistent": 153,
                "state": "eligible",
            }
            with get_connection(db_path) as conn:
                for cid, cluster in [("CASE-SOLO", c_single), ("CASE-DUPS", c_dups), ("CASE-TWO-DATES", c_two)]:
                    upsert_case(
                        conn,
                        {
                            "case_id": cid,
                            "title": cid,
                            "source": "simulated",
                            "source_id": cluster.alerts[0].source_alert_id,
                            "version": 1,
                            "alert_date": cluster.first_alert_date,
                            "change_strength": 0.80,
                            "protected_area_overlap": False,
                            "alerts": [
                                {
                                    "source_alert_id": a.source_alert_id,
                                    "source": a.source,
                                    "alert_date": a.alert_date,
                                    "latitude": a.latitude,
                                    "longitude": a.longitude,
                                    "changed_pixels": a.changed_pixels,
                                }
                                for a in cluster.alerts
                            ],
                            "metrics": base_metrics,
                            "frames": _three_frames(),
                        },
                    )

            client = TestClient(create_app(db_path=db_path, seed_on_startup=False))
            d_solo = client.get("/api/cases/CASE-SOLO").json()
            d_dups = client.get("/api/cases/CASE-DUPS").json()
            d_two = client.get("/api/cases/CASE-TWO-DATES").json()

            self.assertEqual(d_solo["distinct_alert_dates"], 1)
            self.assertEqual(d_dups["distinct_alert_dates"], 1)
            self.assertEqual(d_dups["alert_count"], 5)
            self.assertEqual(d_solo["priority_score"], d_dups["priority_score"])
            self.assertGreater(d_two["priority_score"], d_dups["priority_score"])

    def test_dismissal_requires_reason_and_preserves_original_alert(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            listing = client.get("/api/cases").json()
            ranked_scores = [item["priority_score"] for item in listing["ranked"]]
            self.assertEqual(ranked_scores, sorted(ranked_scores, reverse=True))
            self.assertNotIn("SIM-CLOUD", {item["case_id"] for item in listing["ranked"]})
            self.assertNotIn("para_hotspot_xingu", {item["case_id"] for item in listing["ranked"]})

            bad = client.post(
                "/api/cases/BR051/decision",
                json={"action": "dismiss", "reviewer": "Officer K", "reason": ""},
            )
            self.assertEqual(bad.status_code, 422)

            ok = client.post(
                "/api/cases/BR051/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Officer K",
                    "reason": "Seasonal crop rotation outside forest edge",
                },
            )
            self.assertEqual(ok.status_code, 201)

            detail = client.get("/api/cases/BR051").json()
            self.assertEqual(detail["alerts"][0]["source_alert_id"], "SEED-BR051-01")
            self.assertEqual(len(detail["decisions"]), 1)
            self.assertFalse(detail["confidence_available"])
            self.assertIsNone(detail["calibrated_confidence"])


if __name__ == "__main__":
    unittest.main()
