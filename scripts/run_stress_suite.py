"""CLI runner for Phase 6 extended-site clustering and ranking stability stress tests."""

from __future__ import annotations

import argparse

from backend.stress_test import (
    format_stress_markdown,
    run_ranking_stability_stress_test,
)


def main(argv: list[str] | None = None) -> int:
    """Run extended-site DBSCAN and ranking stability stress test and report results."""
    parser = argparse.ArgumentParser(
        description="Stress-test clustering and ranking stability after the 5 primary cases pass"
    )
    parser.add_argument("--sites", type=int, default=16, help="Additional synthetic sites (default: 16)")
    parser.add_argument("--alerts", type=int, default=180, help="DBSCAN stress alert count (default: 180)")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary instead of JSON")
    args = parser.parse_args(argv)

    report = run_ranking_stability_stress_test(site_count=args.sites, alert_count=args.alerts)
    if args.markdown:
        print(format_stress_markdown(report))
    else:
        print(report.model_dump_json(indent=2))
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
