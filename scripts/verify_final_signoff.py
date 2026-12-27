"""CLI verifier executing the complete 7-phase backend release sign-off suite."""

from __future__ import annotations

import argparse
import sys

from backend.signoff import format_signoff_markdown, run_final_release_signoff


def main(argv: list[str] | None = None) -> int:
    """Run all 9 cross-phase release sign-off gates and exit non-zero on failure."""
    parser = argparse.ArgumentParser(description="Execute Demeter Phase 7 final backend sign-off")
    parser.add_argument("--release-tag", default="v1.0.0", help="Target release tag (default: v1.0.0)")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary instead of JSON")
    args = parser.parse_args(argv)

    report = run_final_release_signoff(release_tag=args.release_tag, quick=False)
    output = format_signoff_markdown(report) if args.markdown else report.model_dump_json(indent=2)
    print(output, file=sys.stdout if report.all_signed_off else sys.stderr)
    return 0 if report.all_signed_off else 1


if __name__ == "__main__":
    raise SystemExit(main())
