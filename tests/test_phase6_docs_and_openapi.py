"""Phase 6 Task 3 backend documentation, architecture overview, and OpenAPI contract tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from backend.app import create_app
from backend.docs_exporter import (
    DEFAULT_OPENAPI_DOC,
    audit_openapi_metadata,
    export_backend_docs,
)
from backend.schema_freeze import FROZEN_API_ROUTES, verify_frozen_api_contract

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase6DocsAndOpenApiTests(unittest.TestCase):
    def test_openapi_metadata_completeness_and_doc_sync(self) -> None:
        app = create_app(seed_on_startup=False)
        verified = verify_frozen_api_contract(app)
        spec = app.openapi()

        self.assertEqual(spec["info"]["version"], verified["contract_version"])
        self.assertGreaterEqual(len(spec.get("tags", [])), 7)

        audit = audit_openapi_metadata(DEFAULT_OPENAPI_DOC)
        self.assertEqual(audit.missing_descriptions, ())
        self.assertEqual(audit.documented_routes, sum(len(v) for v in FROZEN_API_ROUTES.values()))
        self.assertTrue(audit.doc_synced, "backend/OPENAPI_REFERENCE.md drifted from live OpenAPI spec")

    def test_architecture_and_setup_docs_cover_core_modules_and_commands(self) -> None:
        backend_readme = (REPO_ROOT / "backend" / "README.md").read_text(encoding="utf-8")
        architecture = (REPO_ROOT / "backend" / "ARCHITECTURE.md").read_text(encoding="utf-8")

        self.assertIn("python -m backend.docs_exporter --verify", backend_readme)
        self.assertIn("scripts.run_independent_qa", backend_readme)
        self.assertIn("scripts.export_handover_bundle", backend_readme)
        self.assertIn("flowchart LR", architecture)
        self.assertIn("Never Auto-Dismiss Empty Masks", architecture)
        self.assertIn("Uncalibrated Confidence Boundaries", architecture)

    def test_docs_exporter_guards_dist_dir_and_runs_cli_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "api_docs"
            exported = export_backend_docs(out_dir)
            self.assertTrue(exported["openapi_json"].is_file())
            self.assertTrue(exported["openapi_markdown"].is_file())
            parsed = json.loads(exported["openapi_json"].read_text(encoding="utf-8"))
            for route in FROZEN_API_ROUTES:
                self.assertIn(route, parsed["paths"])

            dist_target = REPO_ROOT / "frontend" / "dist" / "docs"
            with self.assertRaises(ValueError):
                export_backend_docs(dist_target)

        proc = subprocess.run(
            [sys.executable, "-m", "backend.docs_exporter", "--verify"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        cli_json = json.loads(proc.stdout)
        self.assertTrue(cli_json["doc_synced"])
        self.assertEqual(cli_json["missing_descriptions"], [])


if __name__ == "__main__":
    unittest.main()
