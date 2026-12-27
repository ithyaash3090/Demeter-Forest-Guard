"""CPU latency and error catalog for a completed Forest-Change evaluation."""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from ml import evaluation as ev
from ml.config import default_ml_config
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.provenance import compute_file_sha256
from ml.siamese_unet import ensure_dataset_permitted


def error_pattern(tp: int, fp: int, fn: int) -> str:
    """Classify by pixel disagreement without inferring a physical cause."""
    if fp == fn == 0:
        return "exact_match"
    if tp + fn == 0:
        return "false_alarm_on_empty_mask"
    if tp == 0:
        return "no_overlap" if fp else "missed_all_change"
    if fp == fn:
        return "equal_errors"
    return "excess_detections" if fp > fn else "missed_pixels_dominate"


def measure(predict, before, after, *, warmup: bool):
    if warmup:
        predict(before, after)
    start = perf_counter_ns()
    scores = predict(before, after)
    return scores, (perf_counter_ns() - start) / 1_000_000


def summarize(rows):
    times = sorted(row["latency_ms"] for row in rows)
    return {
        "pairs": len(rows),
        "mean_ms": mean(times),
        "median_ms": median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "patterns": dict(Counter(row["pattern"] for row in rows)),
        "pixels": {
            key: sum(row[key] for row in rows) for key in ("tp", "fp", "tn", "fn")
        },
    }


def profile_pairs(pairs, read_bytes, report: ev.ModelEvaluationReport, model=None):
    expected = "rgb_diff_baseline" if model is None else "siamese_unet_resnet34"
    if report.model_name != expected or report.test_pair_count != len(pairs):
        raise ValueError("Model or pair count differs from the evaluation")
    if not pairs or any(pair.split != "test" for pair in pairs):
        raise ValueError("Only held-out test pairs can be profiled")
    if model is None:
        predict = ev._rgb_diff_pair_scores
    else:
        model.eval()
        predict = model.predict_raw_score_map

    rows = []
    for pair in pairs:
        before, after, target = ev._open_pair_arrays(pair, read_bytes)
        if model is not None:
            # Match the evaluator's CHW float32 input at batch size one.
            before, after = (
                ev.torch.from_numpy(image.transpose(2, 0, 1) / 255.0)
                .to(dtype=ev.torch.float32)
                .unsqueeze(0)
                .contiguous()
                for image in (before, after)
            )
        scores, elapsed = measure(predict, before, after, warmup=not rows)
        if model is not None:
            if tuple(scores.shape) != (1, 1, *target.shape):
                raise ValueError(f"Misaligned score map for {pair.pair_id}")
            scores = scores.detach().numpy().astype("float64").ravel()
        if ev.NUMPY_AVAILABLE:
            target = target.ravel()
        if report.threshold_on_calibrated:
            validation = report.validation_calibration
            if not validation or not validation.calibration.confidence_available:
                raise ValueError("Missing fitted calibration for calibrated threshold")
            scores = ev._apply_calibration_fast(scores, validation.calibration)
        tp, fp, tn, fn, _ = ev._confusion_counts_and_mean(
            scores, target, report.decision_threshold
        )
        rows.append(
            {
                "pair_id": pair.pair_id,
                "group_id": pair.group_id,
                "latency_ms": elapsed,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "pattern": error_pattern(tp, fp, fn),
                "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            }
        )
    summary = summarize(rows)
    counts = summary["pixels"]
    if (
        sum(counts.values()) != report.valid_pixel_count
        or counts["tp"] + counts["fn"] != report.positive_pixel_count
    ):
        raise ValueError("Test mask totals differ from the evaluation")
    summary["pixel_delta_vs_evaluation"] = {
        key: value - getattr(report.metrics, key) for key, value in counts.items()
    }
    return {
        "model": report.model_name,
        "threshold": report.decision_threshold,
        "threshold_on_calibrated": report.threshold_on_calibrated,
        "checkpoint_sha256": report.provenance.checkpoint_sha256,
        "summary": summary,
        "pairs": rows,
    }


def verify_pixel_parity(
    profiles: list[dict],
    *,
    max_pixel_delta: int = 0,
    strict: bool = False,
) -> dict:
    """Check that CPU benchmark pixel counts match evaluation metrics within tolerance."""
    results = {}
    all_passed = True
    for profile in profiles:
        model_name = profile["model"]
        deltas = profile["summary"]["pixel_delta_vs_evaluation"]
        max_abs_delta = max((abs(int(v)) for v in deltas.values()), default=0)
        passed = max_abs_delta <= max_pixel_delta
        if not passed:
            all_passed = False
        results[model_name] = {
            "passed": passed,
            "max_abs_delta": max_abs_delta,
            "deltas": deltas,
        }
    if strict and not all_passed:
        raise ValueError(
            f"CPU-vs-evaluation pixel parity check failed (max_pixel_delta={max_pixel_delta}): {results}"
        )
    return {
        "passed": all_passed,
        "max_pixel_delta": max_pixel_delta,
        "models": results,
    }


def benchmark(dataset: Path, evaluation: Path, checkpoint: Path | None = None):
    report = ev.HeldOutComparisonReport.model_validate_json(evaluation.read_bytes())
    config = default_ml_config()
    ensure_dataset_permitted(config, report.dataset_id, purpose="evaluation")
    source = next(
        r for r in config.dataset_permissions if r.dataset_id == "Forest-Change"
    )
    if (
        report.dataset_id != source.dataset_id
        or report.dataset_revision != source.pinned_revision
        or not report.zero_split_leakage_verified
        or not report.isolated_from_brazil_sites
        or compute_file_sha256(dataset) != source.sha256
    ):
        raise ValueError(
            "Expected pinned Forest-Change archive and isolated evaluation"
        )
    if dataset.suffix.lower() != ".zip":
        raise ValueError("Provide the pinned zip archive")
    manifest = load_group_isolated_forest_change_manifest(dataset)
    pairs = manifest.splits["test"]
    archive, read_bytes = ev._make_pair_byte_reader(manifest)
    with archive:
        profiles = [profile_pairs(pairs, read_bytes, report.rgb_diff_baseline)]
        if checkpoint is not None:
            siamese = report.siamese_unet
            if (
                not siamese
                or compute_file_sha256(checkpoint)
                != siamese.provenance.checkpoint_sha256
            ):
                raise ValueError("Checkpoint does not match the evaluated model")
            if not (
                ev.TORCH_AVAILABLE and ev.TORCHVISION_AVAILABLE and ev.NUMPY_AVAILABLE
            ):
                raise RuntimeError(
                    "Install torch, torchvision and numpy or omit --checkpoint for RGB only"
                )
            model = ev.load_siamese_checkpoint(
                checkpoint, in_channels=config.model.input_channels, device="cpu"
            )
            with ev.torch.inference_mode():
                profiles.append(profile_pairs(pairs, read_bytes, siamese, model))
    return {
        "dataset_revision": source.pinned_revision,
        "split": "test",
        "evaluation_sha256": compute_file_sha256(evaluation),
        "scope": report.scope_limitation,
        "device": "cpu",
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": ev.np.__version__ if ev.NUMPY_AVAILABLE else None,
        "torch": ev.torch.__version__ if checkpoint else None,
        "torch_threads": ev.torch.get_num_threads() if checkpoint else None,
        "dtype": "float32",
        "eval_mode": True,
        "batch_size": 1,
        "warmup_pairs_per_model": 1,
        "timing_scope": "Score map only, excluding decoding, input conversion, calibration and metrics",
        "parity_check": verify_pixel_parity(profiles),
        "profiles": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/Forest-Change/Forest-Change-dataset.zip"),
    )
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, help="Matching Siamese weights. Omit for RGB only."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("build/ml_benchmark/cpu.json")
    )
    args = parser.parse_args()
    if args.output.resolve() in {
        p.resolve() for p in (args.dataset, args.evaluation, args.checkpoint) if p
    }:
        parser.error("Output must be separate from benchmark inputs")
    result = benchmark(args.dataset, args.evaluation, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for profile in result["profiles"]:
        print(profile["model"], profile["summary"])


if __name__ == "__main__":
    main()
