"""CLI verifier for locked backend dependencies, reproducible cold start, and AST hygiene."""

from __future__ import annotations

import argparse
import sys

from backend.hygiene import run_reproducible_startup_check


def main(argv: list[str] | None = None) -> int:
    """Execute reproducible startup & dependency lock preflight checks."""
    parser = argparse.ArgumentParser(description="Verify Demeter backend startup & dependency lock")
    parser.add_argument("--quiet", action="store_true", help="Suppress JSON report stdout on success")
    args = parser.parse_args(argv)

    report = run_reproducible_startup_check()
    if not args.quiet or not report.all_passed:
        print(report.model_dump_json(indent=2), file=sys.stdout if report.all_passed else sys.stderr)
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
