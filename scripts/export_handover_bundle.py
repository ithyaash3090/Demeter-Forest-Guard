"""Generate and cross-verify a reproducible five-case handover bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.db import get_connection, init_db, seed_default_cases
from backend.exports import safe_export_stem
from backend.ledger import build_five_case_handover_bundle
from backend.models import HandoverManifestBundleResponse
from scripts.verify_handover import checked_reference, inspect_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "build" / "handover"


def verify_materialized_bundle(
    bundle: HandoverManifestBundleResponse,
    output_dir: Path,
    db_path: Path,
) -> dict[str, list[str]]:
    """Cross-verify written JSON/HTML handover artifacts with offline inspect_file checks."""
    failures: dict[str, list[str]] = {}
    reference = checked_reference(ROOT)
    for entry in bundle.cases:
        stem = safe_export_stem(entry.case_id)
        json_path = output_dir / f"{stem}.json"
        html_path = output_dir / f"{stem}.html"
        entry_errors: list[str] = []
        if not json_path.is_file():
            entry_errors.append("missing.json")
        else:
            actual_json_sha = hashlib.sha256(json_path.read_bytes()).hexdigest()
            if actual_json_sha != entry.json_sha256:
                entry_errors.append("sha256.json_mismatch")
            inspection = inspect_file(json_path, reference, database=db_path)
            entry_errors.extend(inspection.get("errors", []))
        if not html_path.is_file():
            entry_errors.append("missing.html")
        else:
            actual_html_sha = hashlib.sha256(html_path.read_bytes()).hexdigest()
            if actual_html_sha != entry.html_sha256:
                entry_errors.append("sha256.html_mismatch")
        if entry_errors:
            failures[entry.case_id] = entry_errors
    return failures


def run_bundle_export(
    *,
    db_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[HandoverManifestBundleResponse, dict[str, list[str]]]:
    """Export all five priority demo cases and verify every generated artifact."""
    if db_path is not None:
        resolved_db = init_db(db_path)
        with get_connection(resolved_db) as conn:
            seed_default_cases(conn)
            bundle = build_five_case_handover_bundle(conn, output_dir=output_dir)
        failures = verify_materialized_bundle(bundle, output_dir, resolved_db)
        return bundle, failures

    with TemporaryDirectory() as tmpdir:
        temp_db = init_db(Path(tmpdir) / "handover.sqlite3")
        with get_connection(temp_db) as conn:
            seed_default_cases(conn)
            bundle = build_five_case_handover_bundle(conn, output_dir=output_dir)
        failures = verify_materialized_bundle(bundle, output_dir, temp_db)
        return bundle, failures


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for exporting and verifying a reproducible 5-case handover bundle."""
    parser = argparse.ArgumentParser(description="Export verified five-case handover bundle")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output folder outside frontend/dist (default: build/handover)",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional SQLite DB path; initializes and seeds a temporary DB when omitted",
    )
    args = parser.parse_args(argv)

    bundle, failures = run_bundle_export(db_path=args.db_path, output_dir=args.output_dir)
    summary = {
        "all_verified": bundle.all_verified and not failures,
        "output_dir": str(args.output_dir.resolve()),
        "case_count": len(bundle.cases),
        "benchmark_sha256": bundle.benchmark_sha256,
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
