"""Release compliance tests for ML dependencies, model card, and audit script."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import audit_ml_release


REPO_ROOT = Path(__file__).resolve().parent.parent


class MLReleaseComplianceTests(unittest.TestCase):
    def test_repo_passes_ml_release_audit(self) -> None:
        ok, errors = audit_ml_release.run_audit(REPO_ROOT)
        self.assertTrue(ok, f"Expected audit to pass, got errors: {errors}")
        self.assertEqual(errors, [])

    def test_detects_unpinned_or_mismatched_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ml").mkdir()
            (root / "ml" / "requirements.txt").write_text("numpy==2.5.5\n", encoding="utf-8")
            (root / "requirements-datasets.txt").write_text("numpy==1.26.0\n", encoding="utf-8")
            shutil.copy(REPO_ROOT / "ml" / "MODEL_CARD.md", root / "ml" / "MODEL_CARD.md")
            shutil.copy(REPO_ROOT / "README.md", root / "README.md")

            ok, errors = audit_ml_release.run_audit(root)
            self.assertFalse(ok)
            self.assertTrue(any("Version mismatch for numpy" in err for err in errors))

    def test_detects_missing_scope_limit_in_model_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ml").mkdir()
            shutil.copy(REPO_ROOT / "ml" / "requirements.txt", root / "ml" / "requirements.txt")
            shutil.copy(REPO_ROOT / "requirements-datasets.txt", root / "requirements-datasets.txt")
            shutil.copy(REPO_ROOT / "README.md", root / "README.md")
            (root / "ml" / "MODEL_CARD.md").write_text("# Empty Model Card\n", encoding="utf-8")

            ok, errors = audit_ml_release.run_audit(root)
            self.assertFalse(ok)
            self.assertTrue(any("No cross-domain accuracy claim" in err for err in errors))


if __name__ == "__main__":
    unittest.main()
