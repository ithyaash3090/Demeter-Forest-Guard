"""CLI utility to audit immutable SQLite decision receipts and record sync checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.db import get_connection, init_db, record_decision, seed_default_cases
from backend.models import DecisionCreateRequest
from backend.receipts import (
    list_sync_checkpoints,
    record_sync_checkpoint,
    verify_case_receipt_chain,
)


def audit_database_receipts(
    db_path: Path,
    *,
    checkpoint_store: str | None = None,
    verified_by: str = "cli-auditor",
) -> dict:
    """Audit every case's signed decision receipt chain and optionally record a checkpoint."""
    with get_connection(db_path) as conn:
        case_ids = [
            str(r[0])
            for r in conn.execute("SELECT case_id FROM cases ORDER BY case_id ASC").fetchall()
        ]
        results = []
        for cid in case_ids:
            audit = verify_case_receipt_chain(conn, cid)
            if audit is not None:
                results.append(audit.model_dump(mode="json"))

        checkpoint = None
        if checkpoint_store:
            checkpoint = record_sync_checkpoint(
                conn,
                target_store=checkpoint_store,
                verified_by=verified_by,
                db_path=db_path,
            ).model_dump(mode="json")
        checkpoints = list_sync_checkpoints(conn).model_dump(mode="json")

    return {
        "db_path": str(db_path.resolve()),
        "all_verified": bool(results) and all(item["all_verified"] for item in results),
        "cases_checked": len(results),
        "results": results,
        "checkpoint_recorded": checkpoint,
        "checkpoints": checkpoints,
    }


def main(argv: list[str] | None = None) -> int:
    """Run receipt chain and checkpoint verification against a database or fresh demo seed."""
    parser = argparse.ArgumentParser(description="Verify SQLite decision receipts and sync checkpoints")
    parser.add_argument("--db-path", type=Path, default=None, help="Existing SQLite DB path")
    parser.add_argument(
        "--checkpoint-store",
        default=None,
        help="Optional store identifier to record an immutable sync checkpoint",
    )
    parser.add_argument("--verified-by", default="cli-auditor", help="Checkpoint verifier identity")
    args = parser.parse_args(argv)

    if args.db_path is not None:
        summary = audit_database_receipts(
            args.db_path,
            checkpoint_store=args.checkpoint_store,
            verified_by=args.verified_by,
        )
    else:
        with TemporaryDirectory() as tmpdir:
            seeded = init_db(Path(tmpdir) / "receipts_audit.sqlite3")
            with get_connection(seeded) as conn:
                seed_default_cases(conn)
                record_decision(
                    conn,
                    "BR051",
                    DecisionCreateRequest(
                        action="monitor",
                        reviewer="Audit CLI",
                        reason="Verify receipt emission in ephemeral DB",
                    ),
                )
            summary = audit_database_receipts(
                seeded,
                checkpoint_store=args.checkpoint_store or "ephemeral-verify",
                verified_by=args.verified_by,
            )

    print(json.dumps(summary, indent=2))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
