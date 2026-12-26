"""Unit tests for Phase 2 Task 1 DBSCAN spatial-temporal alert grouping."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.clustering import AlertPoint, group_alerts_dbscan, haversine_meters


class BackendClusteringTests(unittest.TestCase):
    def test_groups_neighbors_within_500m_and_14_days(self) -> None:
        p1 = AlertPoint("FG-02-A", "simulated", "2024-07-22", -9.4273945, -50.2190203, 110)
        # ~240 m north and 6 days later
        p2 = AlertPoint("FG-02-B", "simulated", "2024-07-28", -9.4252360, -50.2190203, 70)
        dist = haversine_meters(p1.latitude, p1.longitude, p2.latitude, p2.longitude)
        self.assertLess(dist, 500.0)
        self.assertGreater(dist, 200.0)

        clusters = group_alerts_dbscan([p1, p2], radius_m=500.0, window_days=14)
        self.assertEqual(len(clusters), 1)
        self.assertFalse(clusters[0].is_singleton)
        self.assertEqual(clusters[0].distinct_date_count, 2)
        self.assertEqual({a.source_alert_id for a in clusters[0].alerts}, {"FG-02-A", "FG-02-B"})

    def test_retains_isolated_alerts_and_separates_distant_or_late_reports(self) -> None:
        base = AlertPoint("A-1", "simulated", "2024-07-01", -9.4273945, -50.2190203)
        too_far = AlertPoint("A-FAR", "simulated", "2024-07-03", -9.4200000, -50.2190203)  # ~822 m
        too_late = AlertPoint("A-LATE", "simulated", "2024-07-20", -9.4273000, -50.2190203)  # 19 days

        clusters = group_alerts_dbscan([base, too_far, too_late], radius_m=500.0, window_days=14)
        self.assertEqual(len(clusters), 3)
        self.assertTrue(all(c.is_singleton for c in clusters))

    def test_duplicate_pins_on_same_date_do_not_inflate_distinct_date_count(self) -> None:
        dup1 = AlertPoint("PIN-1", "GFW", "2024-08-10", -6.9194452, -52.846526)
        dup2 = AlertPoint("PIN-2", "FIRMS", "2024-08-10", -6.9195000, -52.846550)
        dup3 = AlertPoint("PIN-3", "S2-NDVI", "2024-08-10", -6.9195500, -52.846600)

        clusters = group_alerts_dbscan([dup1, dup2, dup3])
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0].alerts), 3)
        self.assertEqual(clusters[0].distinct_date_count, 1)
        self.assertEqual(clusters[0].distinct_dates, ("2024-08-10",))

    def test_api_endpoint_and_br021_seeded_cluster(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            detail = client.get("/api/cases/BR021")
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(detail.json()["alert_count"], 2)

            resp = client.post(
                "/api/alerts/group",
                json={
                    "alerts": [
                        {
                            "source_alert_id": "R1",
                            "source": "simulated",
                            "alert_date": "2024-07-22",
                            "latitude": -9.4273945,
                            "longitude": -50.2190203,
                        },
                        {
                            "source_alert_id": "R2",
                            "source": "simulated",
                            "alert_date": "2024-07-28",
                            "latitude": -9.4252360,
                            "longitude": -50.2190203,
                        },
                        {
                            "source_alert_id": "SOLO",
                            "source": "simulated",
                            "alert_date": "2024-07-25",
                            "latitude": -9.5000000,
                            "longitude": -50.2190203,
                        },
                    ]
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["total_alerts"], 3)
            self.assertEqual(body["cluster_count"], 2)
            self.assertEqual(body["singleton_count"], 1)


if __name__ == "__main__":
    unittest.main()
