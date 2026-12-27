"""Tests for tamper-evident SQLite triggers, SHA-256 decision ledger, and handover bundles."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_connection
from backend.ledger import (
    GENESIS_CHAIN_HASH,
    build_five_case_handover_bundle,
    record_and_verify_case_ledger,
    verify_decision_hash_chain,
    verify_sqlite_immutability_triggers,
)
from backend.models import CaseLedgerIntegrityResponse
from backend.schema_freeze import verify_frozen_api_contract
from scripts.export_handover_bundle import run_bundle_export

REPO_ROOT = Path(__file__).resolve().parents[1]


class HandoverManifestLedgerTests(unittest.TestCase):
    def test_sqlite_append_only_triggers_block_all_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "ledger.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            client = TestClient(app)

            post = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "monitor",
                    "reviewer": "Audit Officer",
                    "reason": "Verify immutable storage triggers",
                },
            )
            self.assertEqual(post.status_code, 201)
            decision_id = post.json()["decision_id"]

            ledger_resp = client.get("/api/cases/BR021/ledger")
            self.assertEqual(ledger_resp.status_code, 200)

            with get_connection(db_path) as conn:
                triggers, ok = verify_sqlite_immutability_triggers(conn)
                self.assertTrue(ok, triggers)
                self.assertEqual(len(triggers), 6)

                for statement in (
                    f"UPDATE decisions SET reason = 'tampered' WHERE decision_id = {decision_id}",
                    f"DELETE FROM decisions WHERE decision_id = {decision_id}",
                    "UPDATE evidence_snapshots SET queue_state = 'open_review' WHERE case_id = 'BR021'",
                    "DELETE FROM evidence_snapshots WHERE case_id = 'BR021'",
                    "UPDATE handover_manifests SET chain_head_sha256 = '0' WHERE case_id = 'BR021'",
                    "DELETE FROM handover_manifests WHERE case_id = 'BR021'",
                ):
                    with self.assertRaises(sqlite3.DatabaseError):
                        conn.execute(statement)

    def test_decision_hash_chain_evolution_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "chain.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            verify_frozen_api_contract(app)
            client = TestClient(app)

            initial_ledger = CaseLedgerIntegrityResponse.model_validate(
                client.get("/api/cases/BR051/ledger").json()
            )
            self.assertEqual(initial_ledger.chain_head_sha256, GENESIS_CHAIN_HASH)
            self.assertEqual(initial_ledger.decision_count, 0)
            self.assertTrue(initial_ledger.snapshot_verified)
            self.assertTrue(initial_ledger.sites_index_aligned)

            client.post(
                "/api/cases/BR051/decision",
                json={"action": "monitor", "reviewer": "Reviewer 1", "reason": "First check"},
            )
            client.post(
                "/api/cases/BR051/decision",
                json={"action": "escalate", "reviewer": "Reviewer 2", "reason": "Escalated check"},
            )

            updated_ledger = CaseLedgerIntegrityResponse.model_validate(
                client.get("/api/cases/BR051/ledger").json()
            )
            self.assertEqual(updated_ledger.decision_count, 2)
            self.assertEqual(updated_ledger.links[0].previous_sha256, GENESIS_CHAIN_HASH)
            self.assertEqual(
                updated_ledger.links[1].previous_sha256,
                updated_ledger.links[0].entry_sha256,
            )
            self.assertEqual(
                updated_ledger.chain_head_sha256,
                updated_ledger.links[1].entry_sha256,
            )

            detail = client.get("/api/cases/BR051").json()
            from backend.models import DecisionRecord

            records = [DecisionRecord.model_validate(item) for item in detail["decisions"]]
            self.assertTrue(
                verify_decision_hash_chain(
                    records,
                    updated_ledger.links,
                    updated_ledger.chain_head_sha256,
                )
            )
            self.assertFalse(
                verify_decision_hash_chain(
                    records,
                    updated_ledger.links,
                    "f" * 64,
                )
            )

            missing = client.get("/api/cases/DOES-NOT-EXIST/ledger")
            self.assertEqual(missing.status_code, 404)

    def test_five_case_handover_bundle_api_guardrails_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "bundle.sqlite3"
            bundle_dir = tmp_path / "handover_out"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            client = TestClient(app)

            client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Lead QA",
                    "reason": "Change outside the grove",
                },
            )

            api_bundle = client.get("/api/pipeline/handover-bundle")
            self.assertEqual(api_bundle.status_code, 200)
            api_payload = api_bundle.json()
            self.assertTrue(api_payload["all_verified"])
            self.assertEqual(len(api_payload["cases"]), 5)

            dist_target = REPO_ROOT / "frontend" / "dist" / "nested"
            with get_connection(db_path) as conn:
                with self.assertRaises(ValueError):
                    build_five_case_handover_bundle(conn, output_dir=dist_target)
                rechecked = record_and_verify_case_ledger(conn, "BR021", persist_manifest=False)
                self.assertIsNotNone(rechecked)

            bundle, failures = run_bundle_export(db_path=db_path, output_dir=bundle_dir)
            self.assertTrue(bundle.all_verified)
            self.assertEqual(failures, {})
            self.assertTrue((bundle_dir / "manifest.json").is_file())
            self.assertTrue((bundle_dir / "BR021.json").is_file())
            self.assertTrue((bundle_dir / "BR021.html").is_file())

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.export_handover_bundle",
                    "--db-path",
                    str(db_path),
                    "--output-dir",
                    str(tmp_path / "cli_out"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_payload = json.loads(proc.stdout)
            self.assertTrue(cli_payload["all_verified"])
            self.assertEqual(cli_payload["case_count"], 5)
            self.assertEqual(cli_payload["failures"], {})


if __name__ == "__main__":
    unittest.main()
