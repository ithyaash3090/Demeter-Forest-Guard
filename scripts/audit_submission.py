"""CLI auditor for README, ROADMAP, deployment configs, URLs, and HLT-EI-13 metadata."""

from __future__ import annotations

import argparse
import sys

from backend.submission_audit import run_submission_audit


def main(argv: list[str] | None = None) -> int:
    """Run full submission metadata and documentation link audit."""
    parser = argparse.ArgumentParser(description="Audit Team Texperts (HLT-EI-13) submission metadata")
    parser.add_argument("--quiet", action="store_true", help="Suppress JSON report on pass")
    args = parser.parse_args(argv)

    report = run_submission_audit()
    if not args.quiet or not report.all_passed:
        print(report.model_dump_json(indent=2), file=sys.stdout if report.all_passed else sys.stderr)
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
