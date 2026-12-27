"""Tests for immutable SQLite decision receipts, HMAC verification, and sync checkpoints."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_connection
from backend.receipts import (
    GENESIS_RECEIPT_HASH,
    verify_case_receipt_chain,
)
from backend.schema_freeze import verify_frozen_api_contract

REPO_ROOT = Path(__file__).resolve().parents[1]


class SignedReviewReceiptsTests(unittest.TestCase):
    def test_receipts_and_checkpoints_triggers_block_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "receipts.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            verify_frozen_api_contract(app)
            client = TestClient(app)

            d1 = client.post(
                "/api/cases/BR021/decision",
                json={"action": "monitor", "reviewer": "Reviewer A", "reason": "First check"},
            )
            self.assertEqual(d1.status_code, 201)
            d2 = client.post(
                "/api/cases/BR021/decision",
                json={"action": "dismiss", "reviewer": "Reviewer B", "reason": "Outside grove"},
            )
            self.assertEqual(d2.status_code, 201)

            cp_resp = client.post(
                "/api/pipeline/checkpoints",
                json={"target_store": "cpu-primary-wal", "verified_by": "AuditBot"},
            )
            self.assertEqual(cp_resp.status_code, 201)
            cp_list = client.get("/api/pipeline/checkpoints")
            self.assertEqual(cp_list.status_code, 200)
            self.assertEqual(cp_list.json()["total_checkpoints"], 1)

            receipt_resp = client.get("/api/cases/BR021/receipts")
            self.assertEqual(receipt_resp.status_code, 200)
            body = receipt_resp.json()
            self.assertTrue(body["all_verified"])
            self.assertTrue(body["receipt_triggers_verified"])
            self.assertEqual(body["decision_count"], 2)
            self.assertEqual(body["receipt_count"], 2)
            self.assertEqual(body["receipts"][0]["previous_chain_sha256"], GENESIS_RECEIPT_HASH)
            self.assertEqual(
                body["receipts"][1]["previous_chain_sha256"],
                body["receipts"][0]["chain_sha256"],
            )

            with get_connection(db_path) as conn:
                for sql in (
                    "UPDATE decision_receipts SET chain_sha256 = '00'",
                    "DELETE FROM decision_receipts",
                    "UPDATE sync_checkpoints SET db_sha256 = '00'",
                    "DELETE FROM sync_checkpoints",
                ):
                    with self.assertRaises(sqlite3.DatabaseError):
                        conn.execute(sql)

    def test_keyed_hmac_verification_and_missing_receipt_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "hmac.sqlite3"
            with mock.patch.dict(os.environ, {"DEMETER_RECEIPT_KEY": "test-hmac-signing-key"}):
                client = TestClient(create_app(db_path=db_path, imagery_dir=tmp_path / "imagery"))
                client.post(
                    "/api/cases/BR051/decision",
                    json={"action": "escalate", "reviewer": "Lead Officer", "reason": "Keyed audit"},
                )

                valid_audit = client.get("/api/cases/BR051/receipts").json()
                self.assertTrue(valid_audit["all_verified"])
                self.assertTrue(valid_audit["hmac_verified"])
                self.assertEqual(valid_audit["receipts"][0]["signature_scheme"], "hmac-sha256")
                self.assertIsNotNone(valid_audit["receipts"][0]["receipt_hmac_sha256"])

            # Verifying with wrong key fails HMAC check deterministically
            with get_connection(db_path) as conn:
                bad_audit = verify_case_receipt_chain(conn, "BR051", signing_key="wrong-key")
                self.assertIsNotNone(bad_audit)
                self.assertFalse(bad_audit.all_verified)
                self.assertFalse(bad_audit.hmac_verified)
                self.assertTrue(bad_audit.tampered_receipt_ids)

                # Legacy raw insert without receipt is cleanly surfaced as missing_receipt_ids
                conn.execute(
                    """
                    INSERT INTO decisions (
                        case_id, action, reviewer, reason, notes, evidence_version, created_at
                    ) VALUES ('BR051', 'monitor', 'Legacy Script', 'Legacy row', '', 1, '2026-12-27T10:00:00Z')
                    """
                )
                legacy_audit = verify_case_receipt_chain(
                    conn,
                    "BR051",
                    signing_key="test-hmac-signing-key",
                )
                self.assertIsNotNone(legacy_audit)
                self.assertFalse(legacy_audit.all_verified)
                self.assertEqual(len(legacy_audit.missing_receipt_ids), 1)

            self.assertEqual(client.get("/api/cases/UNKNOWN-CASE/receipts").status_code, 404)

    def test_verify_receipts_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.verify_receipts"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["all_verified"])
        self.assertGreaterEqual(payload["cases_checked"], 7)
        self.assertEqual(payload["checkpoints"]["total_checkpoints"], 1)


if __name__ == "__main__":
    unittest.main()
