"""Exercise the release command with small, local benchmark artifacts."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from zipfile import ZipFile

from PIL import Image

from ml import release
from ml.evaluation import compare_models_on_held_out_scores


def make_archive(path: Path) -> None:
    """Preserve real split sizes while keeping each simulated mask to two pixels."""
    image = Image.new("L", (2, 1))
    image.putdata([0, 255])
    png = io.BytesIO()
    image.save(png, format="PNG")
    sizes = {"train": [29] * 8, "val": [7] * 7, "test": [8] + [5] * 9}
    with ZipFile(path, "w") as archive:
        for split, groups in sizes.items():
            for group, size in enumerate(groups):
                for i in range(size):
                    stem = f"{split}_{group}_{i}.png"
                    # The loader groups matching A bytes and only decodes the masks here.
                    archive.writestr(f"{split}/A/{stem}", f"{split}_{group}")
                    archive.writestr(f"{split}/B/{stem}", stem)
                    archive.writestr(f"{split}/label/{stem}", png.getvalue())


class ReleaseTests(TestCase):
    @classmethod
    def setUpClass(cls):
        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        root = Path(work.name)
        cls.archive = root / "pairs.zip"
        make_archive(cls.archive)
        cls.weights = root / "fixture.pt"
        cls.weights.write_bytes(b"synthetic checkpoint, never deserialized")
        cls.evaluation = root / "comparison.json"
        data = {}
        for prefix in ("rgb", "siamese"):
            data[f"{prefix}_val_scores"] = [0.45, 0.55] * 60
            data[f"{prefix}_val_targets"] = [0, 1] * 60
            data[f"{prefix}_test_scores"] = [0.01, 0.99] * 53
            data[f"{prefix}_test_targets"] = [0, 1] * 53
        ev = compare_models_on_held_out_scores(
            **data,
            linked_groups=25,
            test_pair_count=53,
            siamese_checkpoint_path=cls.weights,
            candidate_thresholds=[0.5],
        )
        cls.evaluation.write_bytes(ev.model_dump_json().encode())
        lock = release.load_release()
        lock.archive_sha256 = release.compute_file_sha256(cls.archive)
        lock.evaluation_sha256 = release.compute_file_sha256(cls.evaluation)
        labels = release.label_counts(lock, cls.archive)
        profiles = []
        for model in (ev.rgb_diff_baseline, ev.siamese_unet):
            frozen = lock.models[model.model_name]
            frozen.checkpoint_sha256 = model.provenance.checkpoint_sha256
            frozen.provenance_id = model.provenance.provenance_id
            frozen.parameters = model.validation_calibration.calibration.parameters
            frozen.decision_threshold = model.decision_threshold
            frozen.metrics = model.metrics
            frozen.cpu_pixel_delta = {k: 0 for k in release.COUNTS}
            frozen.reference_p95_ms = 51
            profiles.append(
                {
                    "model": model.model_name,
                    "checkpoint_sha256": frozen.checkpoint_sha256,
                    "threshold": frozen.decision_threshold,
                    "threshold_on_calibrated": True,
                    "pairs": [
                        {
                            "pair_id": pair,
                            "group_id": group,
                            "latency_ms": i,
                            "tp": 1,
                            "tn": 1,
                            "fp": 0,
                            "fn": 0,
                        }
                        for i, (pair, group) in enumerate(labels, start=1)
                    ],
                    "summary": {
                        "pairs": 53,
                        "mean_ms": 27,
                        "median_ms": 27,
                        "p95_ms": 51,
                        "pixels": {"tp": 53, "tn": 53, "fp": 0, "fn": 0},
                        "pixel_delta_vs_evaluation": frozen.cpu_pixel_delta,
                    },
                }
            )
        cls.lock = lock
        cls.cpu_data = json.dumps(
            {
                "evaluation_sha256": lock.evaluation_sha256,
                "dataset_revision": lock.dataset_revision,
                "processor": "fixture",
                "torch_threads": 1,
                "timing_scope": "Score map only, excluding decoding, input conversion, calibration and metrics",
                "device": "cpu",
                "batch_size": 1,
                "warmup_pairs_per_model": 1,
                "split": "test",
                "profiles": profiles,
            }
        )

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "verified"
        self.cpu = self.root / "cpu.json"
        self.cpu.write_text(self.cpu_data)
        self.args = [
            "--checkpoint",
            str(self.weights),
            "--evaluation",
            str(self.evaluation),
            "--dataset",
            str(self.archive),
            "--cpu",
            str(self.cpu),
        ]

    def run_cli(self, *extra, status=1):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(release, "load_release", return_value=self.lock),
            redirect_stderr(stderr),
            redirect_stdout(stdout),
        ):
            code = release.main([*self.args, *extra])
        self.assertEqual(code, status, stderr.getvalue())
        return stderr.getvalue() if code else stdout.getvalue()

    def test_check_only_and_atomic_publication(self):
        self.assertIn("verified benchmark", self.run_cli(status=0))
        self.assertFalse(self.out.exists())
        self.run_cli("--out", str(self.out), "--max-p95-ms", "51", status=0)
        report = json.loads((self.out / "release.json").read_text())
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["cpu"]["latency"][release.UNET]["p95_ms"], 51)
        self.assertEqual(report["unet_minus_rgb"]["f1"], 0)
        review = report["cpu"]["error_review"]
        self.assertEqual(len(review["pairs"]), 53)
        self.assertEqual(sum(group["pair_count"] for group in review["groups"]), 53)
        self.assertEqual(review["pooled"]["unet"]["tp"], 53)
        page = (self.out / "errors.html").read_text(encoding="utf-8")
        self.assertIn(report["cpu"]["report_sha256"], page)
        self.assertNotIn(str(self.root), page)
        md = (self.out / "release.md").read_text()
        self.assertIn("U-Net minus RGB", md)
        self.assertIn(self.lock.scope_limitation, md)
        self.assertNotIn(str(self.root), md)
        self.assertIn("Already exists", self.run_cli("--out", str(self.out)))
        self.assertEqual((self.out / "release.md").read_text(), md)

    def test_corrupt_weights_and_unpinned_archive_block_release(self):
        bad = self.root / "wrong"
        bad.write_bytes(b"incorrect")
        for flag, name in [("--checkpoint", "Checkpoint"), ("--dataset", "archive")]:
            with self.subTest(flag=flag):
                error = self.run_cli(flag, str(bad), "--out", str(self.out))
                self.assertIn(f"{name} SHA-256 mismatch", error)
                self.assertFalse(self.out.exists())

    def test_declared_leakage_and_calibration_changes(self):
        ev = json.loads(self.evaluation.read_bytes())
        ev["zero_split_leakage_verified"] = False
        with self.assertRaisesRegex(ValueError, "dataset, split"):
            release.check_evaluation(self.lock, json.dumps(ev).encode())
        ev["zero_split_leakage_verified"] = True
        model = ev["siamese_unet"]
        model["validation_calibration"]["calibration"]["parameters"]["slope"] += 1
        with self.assertRaisesRegex(ValueError, "validation calibration"):
            release.check_evaluation(self.lock, json.dumps(ev).encode())
        model["decision_threshold"] = 0.8
        with self.assertRaisesRegex(ValueError, "validation threshold"):
            release.check_evaluation(self.lock, json.dumps(ev).encode())

    def test_recomputes_metrics_and_flags_increased_false_positive_rate(self):
        ev = json.loads(self.evaluation.read_bytes())
        model = ev["rgb_diff_baseline"]
        model["metrics"]["iou"] = 0.7
        with self.assertRaisesRegex(ValueError, "confusion counts"):
            release.check_evaluation(self.lock, json.dumps(ev).encode())
        model["metrics"] = release.metrics_from_counts(53, 1, 52, 0).model_dump()
        with self.assertRaisesRegex(ValueError, "regression.*false_positive_rate"):
            release.check_evaluation(self.lock, json.dumps(ev).encode())

    def test_cpu_limit_and_nonfinite_timings(self):
        for value in ("50", "0", "nan", "inf"):
            self.assertIn("p95", self.run_cli("--max-p95-ms", value))
        data = json.loads(self.cpu_data)
        data["profiles"][0]["pairs"][0]["latency_ms"] = float("nan")
        self.cpu.write_text(json.dumps(data))
        self.assertIn("latency_ms", self.run_cli())

    def test_rejects_stale_and_duplicate_cpu_profiles(self):
        for field, value in [
            ("evaluation_sha256", "0" * 64),
            ("dataset_revision", "other"),
        ]:
            data = json.loads(self.cpu_data)
            data[field] = value
            self.cpu.write_text(json.dumps(data))
            self.assertIn("frozen evaluation", self.run_cli())
        data = json.loads(self.cpu_data)
        data["profiles"][1] = data["profiles"][0]
        self.cpu.write_text(json.dumps(data))
        self.assertIn("both models", self.run_cli())

    def test_pair_identity_labels_totals_and_latency_are_independently_checked(self):
        profile = release.Profile.model_validate(
            json.loads(self.cpu_data)["profiles"][0]
        )
        labels = {(p.pair_id, p.group_id): (1, 1) for p in profile.pairs}
        for field, value, message in [
            ("group_id", "wrong", "exactly once"),
            ("tp", 2, "mask"),
            ("latency_ms", 0.5, "CPU mean"),
        ]:
            altered = profile.model_copy(deep=True)
            setattr(altered.pairs[0], field, value)
            with self.assertRaisesRegex(ValueError, message):
                release.check_profile(
                    altered, self.lock.models[release.RGB], labels, None
                )
        profile.pairs[0].tp, profile.pairs[0].fn = 0, 1
        with self.assertRaisesRegex(ValueError, "pixel drift"):
            release.check_profile(profile, self.lock.models[release.RGB], labels, None)

    def test_rgb_only_evaluation_and_unreviewed_bytes_are_blocked(self):
        data = self.evaluation.read_bytes()
        with self.assertRaisesRegex(ValueError, "Evaluation SHA-256"):
            release.check_evaluation(self.lock, data + b"\n")
        rgb = json.loads(data)
        rgb.update(
            siamese_available=False,
            siamese_unet=None,
            siamese_unavailable_reason="Missing weights",
        )
        with self.assertRaisesRegex(ValueError, "RGB-only"):
            release.check_evaluation(self.lock, json.dumps(rgb).encode())

    def test_unexpected_model_settings_block_profiles(self):
        for field, value in [
            ("threshold", 0.8),
            ("threshold_on_calibrated", False),
            ("checkpoint_sha256", "0" * 64),
        ]:
            with self.subTest(field=field):
                data = json.loads(self.cpu_data)
                data["profiles"][1][field] = value
                self.cpu.write_text(json.dumps(data))
                self.assertIn("different weights or threshold", self.run_cli())

    def test_render_failure_leaves_no_partial_bundle(self):
        for renderer in ("markdown", "render_review"):
            with self.subTest(renderer=renderer), mock.patch.object(
                release, renderer, side_effect=OSError("write failed")
            ):
                self.assertIn("write failed", self.run_cli("--out", str(self.out)))
                self.assertFalse(self.out.exists())


class PublishedMetricsTests(TestCase):
    def test_readme_matches_reviewed_thresholds_and_metrics(self):
        reference = release.load_release()
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
            encoding="utf-8"
        )
        for name, label in [
            (release.RGB, "RGB difference"),
            (release.UNET, "Siamese U-Net"),
        ]:
            model = reference.models[name]
            values = " | ".join(
                f"{getattr(model.metrics, key):.6f}" for key in release.METRICS
            )
            self.assertIn(
                f"| {label} | {model.decision_threshold} | {values} |", readme
            )
