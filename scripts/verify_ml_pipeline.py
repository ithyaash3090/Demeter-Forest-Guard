"""Standalone ML pipeline verification CLI.

Checks:
1. 25-group split isolation (zero split leakage across train/val/test).
2. Archive and checkpoint SHA-256 hash integrity against pinned provenance.
3. Metric reproducibility via CPU-vs-evaluation pixel parity diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ml import cpu_benchmark, evaluation as ev
from ml.config import default_ml_config
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.provenance import compute_file_sha256
from ml.siamese_unet import ensure_dataset_permitted


def verify_split_isolation(
    dataset: Path, *, expected_groups: int = 25
) -> dict[str, Any]:
    """Verify group-isolated splits and zero group leakage."""
    manifest = load_group_isolated_forest_change_manifest(dataset)
    split_groups = {
        split: {pair.group_id for pair in pairs}
        for split, pairs in manifest.splits.items()
    }
    all_groups = set().union(*split_groups.values())
    overlaps = {}
    split_names = sorted(split_groups.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            common = sorted(split_groups[s1] & split_groups[s2])
            if common:
                overlaps[f"{s1}_vs_{s2}"] = common

    passed = (
        manifest.zero_split_leakage_verified
        and len(all_groups) == expected_groups
        and not overlaps
    )
    return {
        "passed": passed,
        "expected_groups": expected_groups,
        "observed_groups": len(all_groups),
        "zero_split_leakage_verified": manifest.zero_split_leakage_verified,
        "split_counts": {k: len(v) for k, v in manifest.splits.items()},
        "overlaps": overlaps,
    }


def verify_hash_integrity(
    dataset: Path,
    evaluation: Path | None = None,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Verify dataset archive, evaluation report, and checkpoint SHA-256 hashes."""
    config = default_ml_config()
    ensure_dataset_permitted(config, "Forest-Change", purpose="evaluation")
    source = next(
        r for r in config.dataset_permissions if r.dataset_id == "Forest-Change"
    )
    dataset_sha256 = compute_file_sha256(dataset)
    dataset_ok = dataset_sha256 == source.sha256

    result: dict[str, Any] = {
        "passed": dataset_ok,
        "dataset_sha256": dataset_sha256,
        "expected_dataset_sha256": source.sha256,
        "dataset_match": dataset_ok,
    }

    if evaluation is not None:
        report = ev.HeldOutComparisonReport.model_validate_json(evaluation.read_bytes())
        eval_ok = (
            report.dataset_id == source.dataset_id
            and report.dataset_revision == source.pinned_revision
            and report.zero_split_leakage_verified
            and report.isolated_from_brazil_sites
        )
        result["evaluation_sha256"] = compute_file_sha256(evaluation)
        result["evaluation_valid"] = eval_ok
        result["passed"] = result["passed"] and eval_ok

        if checkpoint is not None:
            ckpt_sha256 = compute_file_sha256(checkpoint)
            siamese = report.siamese_unet
            expected_ckpt = siamese.provenance.checkpoint_sha256 if siamese else None
            ckpt_ok = expected_ckpt is not None and ckpt_sha256 == expected_ckpt
            result["checkpoint_sha256"] = ckpt_sha256
            result["expected_checkpoint_sha256"] = expected_ckpt
            result["checkpoint_match"] = ckpt_ok
            result["passed"] = result["passed"] and ckpt_ok

    return result


def verify_pipeline(
    dataset: Path,
    *,
    evaluation: Path | None = None,
    checkpoint: Path | None = None,
    expected_groups: int = 25,
    max_pixel_delta: int = 0,
) -> dict[str, Any]:
    """Run all ML pipeline verification checks and return a structured report."""
    split_check = verify_split_isolation(dataset, expected_groups=expected_groups)
    hash_check = verify_hash_integrity(
        dataset, evaluation=evaluation, checkpoint=checkpoint
    )

    reproducibility_check: dict[str, Any] | None = None
    repro_ok = True
    if evaluation is not None:
        bench = cpu_benchmark.benchmark(dataset, evaluation, checkpoint)
        reproducibility_check = cpu_benchmark.verify_pixel_parity(
            bench["profiles"], max_pixel_delta=max_pixel_delta
        )
        repro_ok = reproducibility_check["passed"]

    overall_passed = split_check["passed"] and hash_check["passed"] and repro_ok
    return {
        "passed": overall_passed,
        "split_isolation": split_check,
        "hash_integrity": hash_check,
        "metric_reproducibility": reproducibility_check,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/Forest-Change/Forest-Change-dataset.zip"),
        help="Path to the pinned Forest-Change zip archive.",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=None,
        help="Optional HeldOutComparisonReport JSON to verify reproducibility.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional Siamese U-Net checkpoint to verify hash and parity.",
    )
    parser.add_argument(
        "--expected-groups",
        type=int,
        default=25,
        help="Expected number of isolated site groups (default: 25).",
    )
    parser.add_argument(
        "--max-pixel-delta",
        type=int,
        default=0,
        help="Maximum allowed pixel count delta vs evaluation (default: 0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON verification report.",
    )
    args = parser.parse_args(argv)

    report = verify_pipeline(
        args.dataset,
        evaluation=args.evaluation,
        checkpoint=args.checkpoint,
        expected_groups=args.expected_groups,
        max_pixel_delta=args.max_pixel_delta,
    )
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
