"""Unit tests for Phase 4 Task 1 GET /api/cases/{id}/export JSON & HTML handovers."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_case_detail, get_connection, init_db, seed_default_cases
from backend.exports import write_handover_files


class BackendExportTests(unittest.TestCase):
    def test_json_export_contains_case_ordered_history_and_disclaimer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            r1 = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "monitor",
                    "reviewer": "Officer Ananya",
                    "reason": "Checking seasonal field strip",
                    "notes": "Initial look",
                },
            )
            self.assertEqual(r1.status_code, 201)
            r2 = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Officer Vikram",
                    "reason": "Change outside the grove",
                    "notes": "Confirmed crop clearing only",
                },
            )
            self.assertEqual(r2.status_code, 201)

            export_resp = client.get("/api/cases/BR021/export")
            self.assertEqual(export_resp.status_code, 200)
            self.assertIn("application/json", export_resp.headers["content-type"])
            body = export_resp.json()

            self.assertIn("exported_at", body)
            self.assertTrue(body["disclaimer"].strip())
            self.assertEqual(body["case"]["case_id"], "BR021")
            self.assertEqual(body["case"]["version"], 1)
            self.assertEqual(len(body["decision_history"]), 2)
            self.assertEqual(
                [d["action"] for d in body["decision_history"]],
                ["monitor", "dismiss"],
            )
            self.assertEqual(
                [d["reviewer"] for d in body["decision_history"]],
                ["Officer Ananya", "Officer Vikram"],
            )
            self.assertEqual(body["decision_history"], body["case"]["decisions"])
            # Ensure JSON is valid pretty-printed text
            parsed = json.loads(export_resp.text)
            self.assertEqual(parsed["case"]["source_id"], "SEED-BR021-01")

    def test_benchmark_matches_both_formats_without_changing_case_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            client = TestClient(create_app(db_path=root / "db", imagery_dir=root / "imagery"))
            url = "/api/cases/BR021"
            case = client.get(url).json()
            payload = client.get(url + "/export").json()
            self.assertEqual(payload["case"], case)
            benchmark = payload["benchmark"]
            self.assertEqual(benchmark["dataset_id"], "Forest-Change")
            self.assertEqual(benchmark["split_counts"]["test"], 53)
            rgb, siamese = benchmark["models"]
            self.assertEqual((rgb["model_name"], rgb["f1"]), ("rgb_diff_baseline", 0.207488))
            self.assertEqual((siamese["model_name"], siamese["f1"]), ("siamese_unet_resnet34", 0.283121))
            html = client.get(url + "/export?format=html").text
            self.assertIn("<table>", html)
            for row in (rgb, siamese):
                self.assertEqual(row["threshold_selected_on"], "validation_only")
                self.assertEqual(row["evaluation_split"], "test")
                for key in ("model_version", "decision_threshold", "iou", "precision",
                            "recall", "f1", "false_positive_rate"):
                    self.assertIn(f"<td>{row[key]}</td>", html)
            for note in [benchmark["scope_limitation"], *benchmark["limitations"]]:
                self.assertIn(note, html)

    def test_html_export_renders_evidence_and_escapes_untrusted_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            xss_reason = '<script>alert("xss")</script> & grove clear'
            post_resp = client.post(
                "/api/cases/BR051/decision",
                json={
                    "action": "escalate",
                    "reviewer": "Officer <Test>",
                    "reason": xss_reason,
                    "notes": "<img src=x onerror=alert(1)>",
                },
            )
            self.assertEqual(post_resp.status_code, 201)

            html_resp = client.get("/api/cases/BR051/export", params={"format": "html"})
            self.assertEqual(html_resp.status_code, 200)
            self.assertIn("text/html", html_resp.headers["content-type"])
            doc = html_resp.text

            self.assertIn("<!doctype html>", doc)
            self.assertIn("Content-Security-Policy", doc)
            self.assertIn("Case BR051", doc)
            self.assertIn("Evidence Coverage", doc)
            self.assertIn("Decision History (1)", doc)
            self.assertNotIn("<script>alert", doc)
            self.assertNotIn("<img src=x", doc)
            self.assertIn("&lt;script&gt;alert", doc)
            self.assertIn("&lt;img src=x", doc)

    def test_export_returns_404_and_422_for_invalid_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            missing = client.get("/api/cases/UNKNOWN-SITE/export")
            self.assertEqual(missing.status_code, 404)

            bad_fmt = client.get("/api/cases/BR051/export", params={"format": "pdf"})
            self.assertEqual(bad_fmt.status_code, 422)

    def test_write_handover_files_and_unranked_html_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            init_db(db_path)
            with get_connection(db_path) as conn:
                seed_default_cases(conn, imagery_dir=tmp_path / "imagery")
                xingu = get_case_detail(conn, "para_hotspot_xingu")
            self.assertIsNotNone(xingu)
            assert xingu is not None

            files = write_handover_files(
                xingu,
                tmp_path / "exports",
                exported_at="2026-12-27T02:10:00Z",
            )
            self.assertTrue(files["json"].is_file())
            self.assertTrue(files["html"].is_file())
            json_data = json.loads(files["json"].read_text(encoding="utf-8"))
            self.assertEqual(json_data["exported_at"], "2026-12-27T02:10:00Z")
            self.assertEqual(json_data["case"]["queue_state"], "needs_clearer_imagery")
            html_doc = files["html"].read_text(encoding="utf-8")
            self.assertIn("Unranked (Needs clearer imagery)", html_doc)
            self.assertIn("No reviewer decisions recorded.", html_doc)

    def test_export_includes_uncertainty_exclusions_and_non_training_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            fb_resp = client.post(
                "/api/cases/BR021/feedback",
                json={
                    "reviewer": "Field Bot <qa>",
                    "classification": "seasonal_crops",
                    "notes": "Crop rotation <script>alert(1)</script>",
                },
            )
            self.assertEqual(fb_resp.status_code, 201)
            payload = client.get("/api/cases/BR021/export").json()
            self.assertTrue(payload["model_version"])
            self.assertTrue(payload["uncertainty_summary"])
            self.assertTrue(payload["exclusions"])
            self.assertEqual(len(payload["reviewer_feedback"]), 1)
            self.assertTrue(payload["reviewer_feedback"][0]["not_training_label"])
            html_doc = client.get("/api/cases/BR021/export?format=html").text
            self.assertIn("Exclusions &amp; Uncertainty", html_doc)
            self.assertIn("Reviewer Feedback (Separate from Training Labels)", html_doc)
            self.assertIn("seasonal_crops", html_doc)
            self.assertNotIn("<script>alert(1)</script>", html_doc)


if __name__ == "__main__":
    unittest.main()
