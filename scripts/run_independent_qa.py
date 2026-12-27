"""Execute clean-DB regression checks across all API routes with independent fixtures."""

from __future__ import annotations

import argparse
import json

from backend.qa_runner import format_qa_markdown, run_clean_db_route_regression


def main(argv: list[str] | None = None) -> int:
    """Run independent clean-DB regression passes (empty and optionally seeded)."""
    parser = argparse.ArgumentParser(description="Run independent clean-DB API regression QA")
    parser.add_argument(
        "--include-seeded",
        action="store_true",
        help="Also run a seeded-DB regression pass alongside the empty clean-DB pass",
    )
    parser.add_argument("--markdown", action="store_true", help="Render summary in Markdown")
    args = parser.parse_args(argv)

    clean_report = run_clean_db_route_regression(seed_defaults=False)
    reports = [clean_report]
    if args.include_seeded:
        reports.append(run_clean_db_route_regression(seed_defaults=True))

    all_passed = all(rep.all_passed for rep in reports)
    if args.markdown:
        print("\n\n".join(format_qa_markdown(rep) for rep in reports))
    else:
        payload = {
            "all_passed": all_passed,
            "passes": [rep.model_dump(mode="json") for rep in reports],
        }
        print(json.dumps(payload, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
