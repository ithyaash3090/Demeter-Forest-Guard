"""Verify the Forest-Change benchmark release without fitting or loading weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from zipfile import BadZipFile, ZipFile

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ml.calibration import PlattParameters
from ml.config import default_ml_config
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.error_review import build_review, render_review, review_markdown
from ml.evaluation import HeldOutComparisonReport, ModelEvaluationReport
from ml.provenance import MODEL_VERSIONS, compute_file_sha256
from ml.siamese_unet import (
    BinaryChangeMetrics,
    ensure_dataset_permitted,
    metrics_from_counts,
)

LOCK = Path(__file__).with_name("forest_change_v1.json")
RGB = "rgb_diff_baseline"
UNET = "siamese_unet_resnet34"
COUNTS = ("tp", "fp", "tn", "fn")
METRICS = ("iou", "precision", "recall", "f1", "false_positive_rate")
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Milliseconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_version: str
    checkpoint_sha256: Digest | None
    provenance_id: str
    decision_threshold: float = Field(ge=0, le=1)
    parameters: PlattParameters
    metrics: BinaryChangeMetrics
    cpu_pixel_delta: dict[str, int]
    reference_p95_ms: Milliseconds


class Release(BaseModel):
    model_config = ConfigDict(extra="forbid")
    release: Literal["forest-change-v1"]
    dataset_id: Literal["Forest-Change"]
    dataset_revision: str
    archive_sha256: Digest
    evaluation_sha256: Digest
    split_counts: dict[str, int]
    linked_groups: int
    scope_limitation: str
    evaluation_split: Literal["test"]
    threshold_selected_on: Literal["validation_only"]
    threshold_on_calibrated: Literal[True]
    calibration_fitted_on: Literal["validation_only"]
    models: dict[str, FrozenModel]


class PairTiming(BaseModel):
    model_config = ConfigDict(strict=True)
    pair_id: str
    group_id: str
    latency_ms: Milliseconds
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)


class TimingSummary(BaseModel):
    pairs: int
    median_ms: Milliseconds
    mean_ms: Milliseconds
    p95_ms: Milliseconds
    pixels: dict[str, int]
    pixel_delta_vs_evaluation: dict[str, int]


class Profile(BaseModel):
    model: str
    threshold: float
    threshold_on_calibrated: bool
    checkpoint_sha256: Digest | None
    pairs: list[PairTiming] = Field(min_length=1)
    summary: TimingSummary


class CpuReport(BaseModel):
    timing_scope: Literal[
        "Score map only, excluding decoding, input conversion, calibration and metrics"
    ]
    dataset_revision: str
    evaluation_sha256: Digest
    device: Literal["cpu"]
    split: Literal["test"]
    batch_size: Literal[1]
    warmup_pairs_per_model: Literal[1]
    processor: str
    torch_threads: int = Field(gt=0)
    profiles: list[Profile] = Field(min_length=2, max_length=2)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_release(path: Path = LOCK) -> Release:
    release = Release.model_validate_json(path.read_bytes(), strict=True)
    config = default_ml_config()
    ensure_dataset_permitted(config, release.dataset_id, purpose="evaluation")
    source = next(
        r for r in config.dataset_permissions if r.dataset_id == release.dataset_id
    )
    split = config.primary_split
    check(
        split.dataset_id == release.dataset_id
        and release.dataset_revision == source.pinned_revision
        and release.archive_sha256 == source.sha256
        and release.scope_limitation == source.scope_limitation
        and release.split_counts
        == {
            "train": split.train_pairs,
            "val": split.val_pairs,
            "test": split.test_pairs,
        }
        and release.linked_groups == split.linked_groups,
        "Release differs from the configured Forest-Change dataset",
    )
    check(set(release.models) == {RGB, UNET}, "Both frozen models are required")
    for name, model in release.models.items():
        check(
            model.model_version == MODEL_VERSIONS[name],
            f"{name}: model version changed",
        )
        check(
            (model.checkpoint_sha256 is not None) == (name == UNET),
            f"{name}: invalid checkpoint binding",
        )
        check(
            set(model.cpu_pixel_delta) == set(COUNTS), f"{name}: incomplete CPU counts"
        )
        verify_metrics(name, model.metrics)
    return release


def verify_metrics(name: str, metrics: BinaryChangeMetrics) -> None:
    recomputed = metrics_from_counts(*(getattr(metrics, key) for key in COUNTS))
    check(metrics == recomputed, f"{name}: metrics disagree with confusion counts")


def check_model(release: Release, name: str, result: ModelEvaluationReport) -> None:
    frozen = release.models[name]
    provenance = result.provenance
    check(
        result.model_name == provenance.model_name == name
        and result.model_version == provenance.model_version == frozen.model_version
        and result.dataset_id == provenance.dataset_id == release.dataset_id
        and result.dataset_revision
        == provenance.dataset_revision
        == release.dataset_revision
        and result.test_pair_count == release.split_counts["test"]
        and provenance.checkpoint_sha256 == frozen.checkpoint_sha256
        and provenance.provenance_id == frozen.provenance_id
        and not result.fallback_used,
        f"{name}: wrong model, checkpoint or test provenance",
    )
    validation = result.validation_calibration
    check(
        validation is not None
        and validation.threshold_on_calibrated
        and result.threshold_on_calibrated
        and result.threshold_selected_on
        == provenance.threshold.selected_on
        == "validation_only"
        and result.decision_threshold
        == provenance.threshold.value
        == validation.threshold.decision_threshold
        == frozen.decision_threshold
        and result.threshold_objective == validation.threshold.objective == "f1",
        f"{name}: expected the frozen validation threshold on calibrated scores",
    )
    check(
        result.confidence_available
        and result.confidence_payload.calibration_validated
        and result.calibration_fitted_on == "validation_only"
        and result.calibration_method
        == validation.calibration.calibration_method
        == "platt"
        and validation.calibration.confidence_available
        and validation.calibration.parameters == frozen.parameters,
        f"{name}: validation calibration changed or unavailable",
    )
    verify_metrics(name, result.metrics)
    regressions = []
    for key in METRICS:
        actual = getattr(result.metrics, key)
        expected = getattr(frozen.metrics, key)
        worse = actual > expected if key == "false_positive_rate" else actual < expected
        if worse:
            regressions.append(f"{key} {expected} -> {actual}")
    check(not regressions, f"{name}: regression in {', '.join(regressions)}")
    check(
        result.metrics == frozen.metrics,
        f"{name}: metric change requires a new release",
    )


def check_evaluation(release: Release, data: bytes) -> None:
    report = HeldOutComparisonReport.model_validate_json(data, strict=True)
    check(
        report.dataset_id == release.dataset_id
        and report.dataset_revision == release.dataset_revision
        and report.split_counts == release.split_counts
        and report.linked_groups == release.linked_groups
        and report.zero_split_leakage_verified
        and report.isolated_from_brazil_sites
        and report.scope_limitation == release.scope_limitation,
        "Evaluation has different dataset, split or scope information",
    )
    check(
        report.siamese_available and report.siamese_unet is not None,
        "Cannot freeze an RGB-only evaluation",
    )
    check_model(release, RGB, report.rgb_diff_baseline)
    check_model(release, UNET, report.siamese_unet)
    # Also bind fields outside the published table to the original report.
    check(
        hashlib.sha256(data).hexdigest() == release.evaluation_sha256,
        "Evaluation SHA-256 changed",
    )


def label_counts(
    release: Release, archive: Path
) -> dict[tuple[str, str], tuple[int, int]]:
    """Rebuild group-isolated splits from the photograph hashes and count test labels."""
    check(
        compute_file_sha256(archive) == release.archive_sha256,
        "Forest-Change archive SHA-256 mismatch",
    )
    manifest = load_group_isolated_forest_change_manifest(archive)
    labels = {}
    with ZipFile(archive) as source:
        for pair in manifest.splits["test"]:
            with source.open(pair.path_label) as stream, Image.open(stream) as image:
                histogram = image.convert("L").histogram()
            labels[pair.pair_id, pair.group_id] = (
                sum(histogram[128:]),
                sum(histogram[:128]),
            )
    check(len(labels) == release.split_counts["test"], "Incomplete held-out split")
    return labels


def check_profile(
    profile: Profile,
    frozen: FrozenModel,
    labels: dict[tuple[str, str], tuple[int, int]],
    max_p95_ms: float | None,
) -> dict:
    name = profile.model
    check(
        profile.checkpoint_sha256 == frozen.checkpoint_sha256
        and profile.threshold == frozen.decision_threshold
        and profile.threshold_on_calibrated,
        f"{name}: CPU profile uses different weights or threshold",
    )
    pairs = profile.pairs
    check(
        len(pairs) == profile.summary.pairs == len(labels)
        and {(p.pair_id, p.group_id) for p in pairs} == labels.keys(),
        f"{name}: expected every held-out pair and group exactly once",
    )
    for p in pairs:
        check(
            (p.tp + p.fn, p.tn + p.fp) == labels[p.pair_id, p.group_id],
            f"{name}: CPU counts disagree with mask for {p.pair_id}",
        )
    counts = {k: sum(getattr(p, k) for p in pairs) for k in COUNTS}
    delta = {k: counts[k] - getattr(frozen.metrics, k) for k in COUNTS}
    check(
        counts == profile.summary.pixels
        and delta
        == profile.summary.pixel_delta_vs_evaluation
        == frozen.cpu_pixel_delta,
        f"{name}: unexpected CPU pixel drift {delta}",
    )
    times = sorted(p.latency_ms for p in pairs)
    latency = {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "p95_ms": times[math.ceil(len(times) * 0.95) - 1],
    }
    for key, value in latency.items():
        check(
            math.isclose(value, getattr(profile.summary, key)),
            f"{name}: CPU {key} disagrees with pair timings",
        )
    if max_p95_ms is not None:
        check(
            latency["p95_ms"] <= max_p95_ms, f"{name}: CPU p95 exceeds {max_p95_ms} ms"
        )
    return {
        **latency,
        "max_p95_ms": max_p95_ms,
        "p95_change_ms": round(latency["p95_ms"] - frozen.reference_p95_ms, 6),
    }


def validate(
    checkpoint: Path,
    evaluation: Path,
    dataset: Path,
    cpu: Path,
    *,
    max_p95_ms: float | None = None,
) -> dict:
    if max_p95_ms is not None:
        check(
            math.isfinite(max_p95_ms) and max_p95_ms > 0,
            "CPU p95 limit must be positive and finite",
        )
    release = load_release()
    check(
        compute_file_sha256(checkpoint) == release.models[UNET].checkpoint_sha256,
        "Checkpoint SHA-256 mismatch",
    )
    check_evaluation(release, evaluation.read_bytes())
    cpu_data = cpu.read_bytes()
    timings = CpuReport.model_validate_json(cpu_data, strict=True)
    check(
        timings.evaluation_sha256 == release.evaluation_sha256
        and timings.dataset_revision == release.dataset_revision
        and {p.model for p in timings.profiles} == {RGB, UNET},
        "CPU timings must cover both models from the frozen evaluation",
    )
    labels = label_counts(release, dataset)
    latency = {
        p.model: check_profile(p, release.models[p.model], labels, max_p95_ms)
        for p in timings.profiles
    }
    pairs = {profile.model: profile.pairs for profile in timings.profiles}
    rgb, unet = release.models[RGB].metrics, release.models[UNET].metrics
    return {
        "status": "verified",
        **release.model_dump(),
        "unet_minus_rgb": {
            k: round(getattr(unet, k) - getattr(rgb, k), 6) for k in METRICS
        },
        "cpu": {
            "report_sha256": hashlib.sha256(cpu_data).hexdigest(),
            "error_review": build_review(pairs[RGB], pairs[UNET]),
            "timing_scope": timings.timing_scope,
            "batch_size": timings.batch_size,
            "warmup_pairs_per_model": timings.warmup_pairs_per_model,
            "processor": timings.processor,
            "torch_threads": timings.torch_threads,
            "latency": latency,
        },
    }


def markdown(report: dict) -> str:
    lines = [
        f"# {report['release']} verified benchmark",
        "",
        f"Each detector was evaluated on {report['split_counts']['test']} held-out pairs.",
        report["scope_limitation"],
        "Thresholds apply to validation-fitted Platt outputs on Forest-Change only.",
        "An empty mask cannot rule out change.",
        "",
        "| Test model | Threshold | IoU | Precision | Recall | F1 | False positive rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, model in report["models"].items():
        values = " | ".join(f"{model['metrics'][k]:.6f}" for k in METRICS)
        lines.append(f"| {name} | {model['decision_threshold']} | {values} |")
    changes = " | ".join(f"{report['unet_minus_rgb'][k]:+.6f}" for k in METRICS)
    lines.extend(
        [
            f"| U-Net minus RGB | | {changes} |",
            "",
            "## CPU score map timings",
            "",
            "One pair per call after warmup. Pixel differences are CPU minus the saved evaluation.",
            "",
            "| Model | Median ms | p95 ms | p95 change ms | TP difference | FP difference |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, latency in report["cpu"]["latency"].items():
        delta = report["models"][name]["cpu_pixel_delta"]
        lines.append(
            f"| {name} | {latency['median_ms']:.3f} | {latency['p95_ms']:.3f} | "
            f"{latency['p95_change_ms']:+.3f} | {delta['tp']:+d} | {delta['fp']:+d} |"
        )
    limit = report["cpu"]["latency"][UNET]["max_p95_ms"]
    lines.extend(
        [
            "",
            f"Both models met the {limit:g} ms p95 limit."
            if limit is not None
            else "No p95 limit was specified.",
            "The cause of the U-Net count differences is unverified."
            if any(report["models"][UNET]["cpu_pixel_delta"].values())
            else "CPU counts match the evaluation for U-Net.",
            "",
            f"Checkpoint SHA-256 `{report['models'][UNET]['checkpoint_sha256']}`",
            f"Evaluation SHA-256 `{report['evaluation_sha256']}`",
        ]
    )
    lines.extend(review_markdown(report["cpu"]["error_review"]))
    return "\n".join(lines) + "\n"


def publish(report: dict, destination: Path) -> None:
    """Publish the complete release together, preserving any previous release."""
    if destination.exists():
        raise FileExistsError(
            f"Choose a new output directory. Already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        (bundle / "release.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (bundle / "release.md").write_text(markdown(report), encoding="utf-8")
        (bundle / "errors.html").write_text(render_review(report), encoding="utf-8")
        bundle.rename(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/Forest-Change/Forest-Change-dataset.zip"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument(
        "--cpu", type=Path, required=True, help="P4-T2 CPU profile JSON"
    )
    parser.add_argument(
        "--max-p95-ms", type=float, help="Optional latency ceiling for both models"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New directory for release.json, release.md and errors.html. Omit to check only.",
    )
    args = parser.parse_args(argv)
    try:
        report = validate(
            args.checkpoint,
            args.evaluation,
            args.dataset,
            args.cpu,
            max_p95_ms=args.max_p95_ms,
        )
        if args.out:
            publish(report, args.out)
    except ValidationError as exc:
        for error in exc.errors(include_input=False)[:5]:
            path = ".".join(map(str, error["loc"]))
            print(f"Release blocked at {path}: {error['msg']}", file=sys.stderr)
        return 1
    except (OSError, ValueError, BadZipFile) as exc:
        print(f"Release blocked: {exc}", file=sys.stderr)
        return 1
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
