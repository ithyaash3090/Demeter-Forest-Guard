"""Release compliance tests for ML dependencies, model card, and audit script."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import audit_ml_release


REPO_ROOT = Path(__file__).resolve().parent.parent


class MLReleaseComplianceTests(unittest.TestCase):
    def test_detects_imagery_conflict_even_when_ml_and_dataset_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ml").mkdir()
            (root / "imagery").mkdir()
            (root / "ml/requirements.txt").write_text("pillow==12.1.0\n")
            (root / "requirements-datasets.txt").write_text("Pillow==12.1.0\n")
            (root / "imagery/requirements.txt").write_text("Pillow==12.2.0\n-r ../requirements-datasets.txt\n")
            errors = audit_ml_release.check_requirements_alignment(root)
            self.assertEqual(len(errors), 1)
            self.assertIn("Version mismatch for pillow", errors[0])
            self.assertIn("imagery/requirements.txt:1", errors[0])
            (root / "requirements-datasets.txt").write_text("-r imagery/requirements.txt\n")
            self.assertTrue(any("Circular" in e for e in audit_ml_release.check_requirements_alignment(root)))

    def test_packaged_and_documented_metrics_must_match_frozen_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("README.md", "ml/MODEL_CARD.md", "ml/forest_change_v1.json",
                         "backend/forest_change_benchmark.json"):
                (root / name).parent.mkdir(exist_ok=True)
                shutil.copy(REPO_ROOT / name, root / name)
            check = audit_ml_release.check_docs_and_benchmarks
            self.assertEqual(check(root), [])
            evaluation = root / "build/ml_benchmark/forest_change_p3t4.json"
            evaluation.parent.mkdir(parents=True)
            evaluation.write_text("{}", encoding="utf-8")
            self.assertTrue(any("Invalid evaluation evidence" in error for error in check(root)))
            evaluation.unlink()
            path = root / "README.md"
            path.write_text(path.read_text(encoding="utf-8").replace("0.283121", "0.983121"), encoding="utf-8")
            self.assertIn("README.md benchmark mismatch for Siamese U-Net", check(root))
            data = root / "backend/forest_change_benchmark.json"
            payload = json.loads(data.read_bytes())
            payload["models"][1]["f1"] = 0.983121
            data.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(any("siamese_unet_resnet34.f1" in error for error in check(root)))
            data.unlink()
            self.assertTrue(any("Invalid benchmark release" in error for error in check(root)))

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
