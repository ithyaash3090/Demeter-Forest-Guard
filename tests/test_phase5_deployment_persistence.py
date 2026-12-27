"""Phase 5 Task 3 deployment runtime and persistent SQLite restart verification tests."""

import json
import subprocess
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.runtime import (
    DeploymentConfig,
    build_deployed_app,
    configure_sqlite_persistence,
    load_deployment_config,
    validate_persistent_db_path,
    verify_persistent_storage_across_restarts,
)
from backend.schema_freeze import verify_frozen_api_contract

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase5DeploymentPersistenceTests(unittest.TestCase):
    def test_environment_config_and_safe_path_validation(self) -> None:
        cfg = load_deployment_config(
            {
                "DEMETER_DB_PATH": "build/custom.sqlite3",
                "DEMETER_IMAGERY_DIR": "build/imagery",
                "DEMETER_ALLOWED_ORIGINS": "https://demeter.example.org, http://localhost:5173",
                "HOST": "127.0.0.1",
                "PORT": "8085",
                "DEMETER_MOUNT_FRONTEND": "false",
                "DEMETER_SEED_ON_STARTUP": "true",
            }
        )
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.port, 8085)
        self.assertEqual(
            cfg.allowed_origins,
            ("https://demeter.example.org", "http://localhost:5173"),
        )
        self.assertFalse(cfg.mount_frontend)
        self.assertTrue(cfg.seed_on_startup)

        with self.assertRaises(ValueError):
            load_deployment_config({"PORT": "70000"})

        with tempfile.TemporaryDirectory() as tmpdir:
            dist_dir = Path(tmpdir) / "dist"
            dist_dir.mkdir(parents=True)
            with self.assertRaises(ValueError):
                validate_persistent_db_path(dist_dir / "demeter.sqlite3", dist_dir=dist_dir)

    def test_sqlite_wal_persistence_and_optional_static_frontend_mount(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "data" / "demeter.sqlite3"
            dist_dir = tmp_path / "dist"
            dist_dir.mkdir(parents=True)
            (dist_dir / "index.html").write_text("<html><body>Demeter UI</body></html>", encoding="utf-8")

            persistence = configure_sqlite_persistence(db_path, journal_mode="WAL", synchronous="NORMAL")
            self.assertEqual(persistence["journal_mode"], "WAL")
            self.assertEqual(persistence["synchronous"], "NORMAL")
            self.assertEqual(persistence["integrity_check"], "ok")

            cfg = DeploymentConfig(
                db_path=db_path,
                imagery_dir=tmp_path / "imagery",
                dist_dir=dist_dir,
                host="127.0.0.1",
                port=8000,
                allowed_origins=("*",),
                mount_frontend=True,
                seed_on_startup=True,
            )
            app = build_deployed_app(cfg)
            verify_frozen_api_contract(app)
            client = TestClient(app)

            self.assertEqual(client.get("/health").json()["status"], "ok")
            self.assertIn("Demeter UI", client.get("/").text)
            self.assertEqual(client.get("/api/cases/BR051").json()["case_id"], "BR051")

    def test_persistence_setup_releases_the_database_before_return(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "demo.sqlite3"
            configure_sqlite_persistence(db)
            # Keep a reference so the check does not depend on garbage collection.
            connection = sqlite3.connect(db)
            try:
                with patch("backend.runtime.init_db", return_value=db), patch(
                    "backend.runtime.sqlite3.connect", return_value=connection
                ):
                    configure_sqlite_persistence(db)
                with self.assertRaises(sqlite3.ProgrammingError):
                    connection.execute("SELECT 1")
            finally:
                connection.close()

    def test_persistent_storage_survives_full_fastapi_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "volume" / "demeter.sqlite3"
            report = verify_persistent_storage_across_restarts(
                db_path=db_path,
                imagery_dir=tmp_path / "imagery",
                case_id="BR051",
            )
            self.assertTrue(report.all_passed, report)
            self.assertEqual(report.integrity_check, "ok")
            self.assertEqual(report.journal_mode, "WAL")
            self.assertGreaterEqual(report.initial_case_count, 7)
            self.assertEqual(report.initial_case_count, report.restarted_case_count)
            self.assertGreaterEqual(report.preserved_decision_count, 2)
            self.assertTrue(report.export_decisions_match)
            self.assertTrue(report.raw_counts_preserved)

    def test_deployment_artifacts_and_runtime_cli(self) -> None:
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("DEMETER_DB_PATH=/var/data/demeter.sqlite3", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("backend.runtime", dockerfile)

        render_cfg = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("mountPath: /var/data", render_cfg)
        self.assertIn("healthCheckPath: /health", render_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cli_restart.sqlite3"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "backend.runtime",
                    "--verify-persistence",
                    "--db-path",
                    str(db_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["all_passed"])
            self.assertEqual(payload["integrity_check"], "ok")


if __name__ == "__main__":
    unittest.main()
