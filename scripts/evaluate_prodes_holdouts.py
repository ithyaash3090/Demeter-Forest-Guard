"""CLI entrypoint for Brazil PRODES geographic-holdout auditing and evaluation.

Kept strictly separate from Forest-Change v1 and #143-#148. Real training
requires external INPE PRODES annual clearing labels kept outside Git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ml.prodes_holdouts import (
    ExternalProdesLabelsRequiredError,
    audit_brazil_catalogue_prodes_readiness,
)
from ml.prodes_pipeline import (
    ProdesPipelineConfig,
    load_external_prodes_dataset,
    make_synthetic_prodes_smoke_samples,
    train_and_evaluate_prodes_pipeline,
)


def _write_json(path: Path | None, payload: dict) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Brazil PRODES geographic-holdout audit, RGB baseline, and training/eval pipeline."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser(
        "audit-catalogue",
        help="Audit the 102 Brazilian sites for geographic region grouping and external PRODES label availability.",
    )
    p_audit.add_argument("--prodes-dir", type=Path, default=None)
    p_audit.add_argument("--out", type=Path, default=None)

    p_train = sub.add_parser(
        "train-eval",
        help="Train/evaluate on an external INPE PRODES manifest (or synthetic smoke fixture if explicitly flagged).",
    )
    p_train.add_argument("--manifest", type=Path, default=None)
    p_train.add_argument("--allow-synthetic-smoke", action="store_true")
    p_train.add_argument("--rgb-fallback", action="store_true")
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--checkpoint-out", type=Path, default=None)
    p_train.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.command == "audit-catalogue":
        summary = audit_brazil_catalogue_prodes_readiness(external_prodes_dir=args.prodes_dir)
        _write_json(args.out, summary)
        return 0

    cfg = ProdesPipelineConfig(epochs=args.epochs, seed=args.seed)
    try:
        if args.allow_synthetic_smoke:
            samples = make_synthetic_prodes_smoke_samples(seed=args.seed)
            report = train_and_evaluate_prodes_pipeline(
                samples,
                config=cfg,
                require_external_labels=True,
                allow_synthetic_fixture=True,
                use_rgb_fallback=args.rgb_fallback,
                checkpoint_out=args.checkpoint_out,
            )
        else:
            if args.manifest is None:
                raise ExternalProdesLabelsRequiredError(
                    "No --manifest supplied. External INPE PRODES labels are required for real training."
                )
            samples = load_external_prodes_dataset(args.manifest)
            report = train_and_evaluate_prodes_pipeline(
                samples,
                config=cfg,
                require_external_labels=True,
                allow_synthetic_fixture=False,
                use_rgb_fallback=args.rgb_fallback,
                checkpoint_out=args.checkpoint_out,
            )
    except ExternalProdesLabelsRequiredError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    _write_json(args.out, report.model_dump())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
