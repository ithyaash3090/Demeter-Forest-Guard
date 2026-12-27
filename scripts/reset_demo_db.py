"""Deterministically reset the rehearsal SQLite DB or run live stability probing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.rehearsal import reset_demo_database, run_rehearsal_stability_probe

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEMO_DB = ROOT / "build" / "demo_rehearsal.sqlite3"


def main(argv: list[str] | None = None) -> int:
    """Reset the local demo SQLite DB cleanly or probe multi-round rehearsal stability."""
    parser = argparse.ArgumentParser(description="Deterministic demo DB reset and stability CLI")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DEMO_DB,
        help="Target SQLite path outside frontend/dist (default: build/demo_rehearsal.sqlite3)",
    )
    parser.add_argument(
        "--verify-stability",
        action="store_true",
        help="Run deterministic reset comparison + multi-round walkthrough stability soak",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Walkthrough soak rounds when --verify-stability is set (default: 3)",
    )
    args = parser.parse_args(argv)

    if args.verify_stability:
        report = run_rehearsal_stability_probe(rounds=args.rounds)
        print(report.model_dump_json(indent=2))
        return 0 if report.all_passed else 1

    result = reset_demo_database(args.db_path, remove_existing=True)
    print(json.dumps(result, indent=2))
    return 0 if result["five_case_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
