#!/usr/bin/env python3
"""Validate unseen-region/season calibration, release gates, and immutable model cards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError

from ml.local_calibration import (
    CalibrationEvaluationSample,
    ImmutableModelCard,
    ReleaseGateCriteria,
    build_untested_baseline_model_card,
    publish_local_calibration_bundle,
    render_immutable_model_card_markdown,
    validate_local_calibration_and_release,
    verify_immutable_model_card,
)

DEFAULT_CARD_JSON = Path("ml/local_calibration_card.json")
DEFAULT_CARD_MD = Path("ml/LOCAL_CALIBRATION_MODEL_CARD.md")


def load_evaluation_payload(path: Path) -> dict[str, Any]:
    """Parse a JSON evaluation bundle containing samples and optional gate criteria."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "samples" not in payload:
        raise ValueError("Evaluation JSON must be an object containing a 'samples' list")
    return payload


def run_from_json(
    input_path: Path,
    *,
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> ImmutableModelCard:
    """Execute validation-only calibration and release-gate validation on JSON samples."""
    payload = load_evaluation_payload(input_path)
    samples = [CalibrationEvaluationSample.model_validate(item) for item in payload["samples"]]
    criteria_raw = payload.get("criteria")
    criteria = ReleaseGateCriteria.model_validate(criteria_raw) if criteria_raw else None

    card = validate_local_calibration_and_release(
        samples,
        model_id=payload.get("model_id", "siamese_unet_resnet34"),
        model_version=payload.get("model_version"),
        checkpoint_ref=payload.get("checkpoint_ref"),
        checkpoint_sha256=payload.get("checkpoint_sha256"),
        calibration_method=payload.get("calibration_method", "platt"),
        threshold_objective=payload.get("threshold_objective", "f1"),
        criteria=criteria,
        dataset_boundaries=payload.get("dataset_boundaries"),
        extra_limitations=payload.get("extra_limitations"),
    )
    if out_dir is not None:
        publish_local_calibration_bundle(card, out_dir, overwrite=overwrite)
    return card


def sync_baseline_card(repo_root: Path) -> tuple[Path, Path]:
    """Write the fail-closed baseline immutable model card JSON and Markdown."""
    card = build_untested_baseline_model_card()
    json_path = repo_root / DEFAULT_CARD_JSON
    md_path = repo_root / DEFAULT_CARD_MD
    json_path.write_text(
        json.dumps(card.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_immutable_model_card_markdown(card), encoding="utf-8")
    return json_path, md_path


def verify_card_files(json_path: Path, md_path: Path | None = None) -> ImmutableModelCard:
    """Verify an immutable JSON model card and optionally its rendered Markdown."""
    card = verify_immutable_model_card(json_path)
    if md_path is not None:
        expected_md = render_immutable_model_card_markdown(card)
        actual_md = md_path.read_text(encoding="utf-8")
        if actual_md != expected_md:
            raise ValueError(
                f"Markdown card {md_path} does not match canonical rendering for {card.card_sha256}"
            )
    return card


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-card", type=Path, help="Path to local_calibration_card.json")
    parser.add_argument(
        "--verify-markdown",
        type=Path,
        help="Optional Markdown card to check against --verify-card",
    )
    parser.add_argument("--run-json", type=Path, help="JSON evaluation payload path")
    parser.add_argument("--out", type=Path, help="Destination bundle directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite bundle files")
    parser.add_argument(
        "--require-gate-pass",
        action="store_true",
        help="Exit non-zero if release gate blocks case confidence",
    )
    parser.add_argument(
        "--sync-baseline",
        action="store_true",
        help="Write canonical untested baseline card files under ml/",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root for --sync-baseline",
    )
    args = parser.parse_args(argv)

    try:
        if args.sync_baseline:
            json_path, md_path = sync_baseline_card(args.repo_root)
            card = verify_card_files(json_path, md_path)
            print(f"Synced baseline immutable card {card.card_sha256}")
            return 0

        if args.verify_card is not None:
            card = verify_card_files(args.verify_card, args.verify_markdown)
            print(
                f"Verified immutable model card {card.card_sha256} "
                f"(case_confidence_enabled={card.case_confidence_enabled})"
            )
            if args.require_gate_pass and not card.release_gate.passed:
                print(f"Release gate blocked: {card.release_gate.summary}", file=sys.stderr)
                return 2
            return 0

        if args.run_json is not None:
            card = run_from_json(args.run_json, out_dir=args.out, overwrite=args.overwrite)
            print(render_immutable_model_card_markdown(card))
            if args.require_gate_pass and not card.release_gate.passed:
                print(f"Release gate blocked: {card.release_gate.summary}", file=sys.stderr)
                return 2
            return 0

        parser.error("Specify one of --verify-card, --run-json, or --sync-baseline")
    except (OSError, ValueError, ValidationError, json.JSONDecodeError) as exc:
        print(f"Calibration release check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
