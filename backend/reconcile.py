"""Edge-case priority reconciliation, snapshot backfill, and export parity auditor."""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .db import (
    get_case_detail,
    get_connection,
    init_db,
    seed_default_cases,
    utc_now_iso,
)
from .exports import build_case_export, render_case_handover_html, safe_export_stem
from .scoring import compute_priority


@dataclass(frozen=True)
class CaseReconciliationReport:
    """Audit and repair outcome for a single SQLite case record."""

    case_id: str
    anomalies_found: tuple[str, ...]
    repairs_applied: tuple[str, ...]
    priority_before: float | None
    priority_after: float | None
    export_stem: str
    export_parity_ok: bool
    healthy: bool


@dataclass(frozen=True)
class DatabaseReconciliationSummary:
    """Repository-wide reconciliation result across every case in SQLite."""

    db_path: str
    total_cases: int
    healthy_cases: int
    repaired_cases: int
    all_healthy: bool
    cases: tuple[CaseReconciliationReport, ...]


def _expected_priority_fields(
    row: sqlite3.Row,
    *,
    distinct_alert_dates: int,
) -> tuple[float | None, float, list[str], str]:
    breakdown_rows = json.loads(row["priority_breakdown_json"] or "[]")
    protected_item = next(
        (item for item in breakdown_rows if item.get("factor") == "protected_area"),
        None,
    )
    protected_overlap: bool | None
    if row["protected_area"] is not None:
        protected_overlap = bool(str(row["protected_area"]).strip())
    elif protected_item is not None and protected_item.get("available"):
        awarded = protected_item.get("awarded")
        protected_overlap = bool(awarded is not None and float(awarded) > 0.0)
    else:
        protected_overlap = None

    change_strength: float | None = (
        float(row["model_score"]) if row["model_score"] is not None else None
    )
    if change_strength is None:
        strength_item = next(
            (item for item in breakdown_rows if item.get("factor") == "change_strength"),
            None,
        )
        if strength_item is not None and strength_item.get("available") and strength_item.get("awarded") is not None:
            max_pts = float(strength_item.get("max_points") or 30.0)
            if max_pts > 0:
                change_strength = float(strength_item["awarded"]) / max_pts
    if change_strength is None and row["flagged_pixels"]:
        change_strength = min(1.0, max(0.25, int(row["flagged_pixels"]) / 500.0))

    result = compute_priority(
        queue_state=str(row["queue_state"]),
        change_strength=change_strength,
        persistence=row["persistence"],
        visible_pixels=row["visible_pixels"],
        distinct_alert_dates=distinct_alert_dates,
        protected_area_overlap=protected_overlap,
        confidence_available=row["calibrated_confidence"] is not None,
    )
    breakdown_json = json.dumps([item.model_dump(mode="json") for item in result.breakdown])
    return result.normalized_score, result.normalized_max, list(result.missing_inputs), breakdown_json


def audit_and_repair_case(
    conn: sqlite3.Connection,
    case_id: str,
    *,
    apply_repairs: bool = False,
) -> CaseReconciliationReport | None:
    """Inspect one case for scoring drift, missing snapshots, or export mismatches."""
    row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        return None

    anomalies: list[str] = []
    repairs: list[str] = []

    date_row = conn.execute(
        "SELECT COUNT(DISTINCT alert_date) FROM case_alerts WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    distinct_dates = int(date_row[0]) if date_row is not None else 0
    if distinct_dates == 0:
        distinct_dates = 1

    priority_before = row["priority_score"]
    expected_score, expected_max, required_missing, expected_breakdown = _expected_priority_fields(
        row,
        distinct_alert_dates=distinct_dates,
    )
    existing_missing = json.loads(row["missing_inputs_json"] or "[]")
    merged_missing = list(dict.fromkeys([*existing_missing, *required_missing]))

    queue_state = str(row["queue_state"])
    score_out_of_range = priority_before is not None and not (0.0 <= float(priority_before) <= 100.0)
    unranked_with_score = queue_state != "ranked" and priority_before is not None
    ranked_missing_score = queue_state == "ranked" and priority_before is None
    missing_drift = set(required_missing) - set(existing_missing)
    max_val = row["priority_max"]
    max_drift = max_val is None or not (0.0 < float(max_val) <= 100.0)

    if (
        score_out_of_range
        or unranked_with_score
        or ranked_missing_score
        or missing_drift
        or max_drift
    ):
        anomalies.append("priority.normalization_drift")
        if apply_repairs:
            conn.execute(
                """
                UPDATE cases
                SET priority_score = ?,
                    priority_max = ?,
                    missing_inputs_json = ?,
                    priority_breakdown_json = ?,
                    updated_at = ?
                WHERE case_id = ?
                """,
                (
                    expected_score if queue_state == "ranked" else None,
                    expected_max,
                    json.dumps(merged_missing),
                    expected_breakdown,
                    utc_now_iso(),
                    case_id,
                ),
            )
            repairs.append("priority.recomputed")

    missing_versions = conn.execute(
        """
        SELECT DISTINCT d.evidence_version
        FROM decisions d
        LEFT JOIN evidence_snapshots s
          ON s.case_id = d.case_id AND s.evidence_version = d.evidence_version
        WHERE d.case_id = ? AND s.case_id IS NULL
        ORDER BY d.evidence_version ASC
        """,
        (case_id,),
    ).fetchall()
    if missing_versions:
        anomalies.append("snapshots.missing_for_decision_version")
        if apply_repairs:
            now_iso = utc_now_iso()
            for ver_row in missing_versions:
                ver = int(ver_row[0])
                conn.execute(
                    """
                    INSERT OR IGNORE INTO evidence_snapshots (
                        case_id, evidence_version, source, source_id, alert_date, queue_state,
                        priority_score, coverage_ab, coverage_followup, persistence,
                        flagged_pixels, visible_pixels, persistent_pixels, captured_at
                    )
                    SELECT
                        case_id, ?, source, source_id, alert_date, queue_state,
                        priority_score, coverage_ab, coverage_followup, persistence,
                        flagged_pixels, visible_pixels, persistent_pixels, ?
                    FROM cases
                    WHERE case_id = ?
                    """,
                    (ver, now_iso, case_id),
                )
            repairs.append("snapshots.backfilled_missing")

    detail = get_case_detail(conn, case_id)
    assert detail is not None
    export_stem = safe_export_stem(detail.case_id)
    export_payload = build_case_export(detail)
    html_doc = render_case_handover_html(export_payload)
    export_parity_ok = (
        export_payload.decision_history == detail.decisions
        and "Content-Security-Policy" in html_doc
        and all(dec.reason in html_doc for dec in detail.decisions)
    )
    if not export_parity_ok:
        anomalies.append("export.parity_mismatch")

    remaining_ok = export_parity_ok and (not anomalies or len(repairs) == len(anomalies))
    return CaseReconciliationReport(
        case_id=case_id,
        anomalies_found=tuple(anomalies),
        repairs_applied=tuple(repairs),
        priority_before=priority_before,
        priority_after=detail.priority_score,
        export_stem=export_stem,
        export_parity_ok=export_parity_ok,
        healthy=remaining_ok,
    )


def reconcile_database(
    db_path: Path | str,
    *,
    apply_repairs: bool = False,
) -> DatabaseReconciliationSummary:
    """Audit and optionally repair all cases in an initialized SQLite database."""
    resolved = Path(db_path).resolve()
    with get_connection(resolved) as conn:
        case_ids = [
            str(r[0])
            for r in conn.execute("SELECT case_id FROM cases ORDER BY case_id ASC").fetchall()
        ]
        reports = tuple(
            report
            for cid in case_ids
            if (report := audit_and_repair_case(conn, cid, apply_repairs=apply_repairs))
            is not None
        )

    healthy_cases = sum(1 for item in reports if item.healthy)
    repaired_cases = sum(1 for item in reports if item.repairs_applied)
    return DatabaseReconciliationSummary(
        db_path=str(resolved),
        total_cases=len(reports),
        healthy_cases=healthy_cases,
        repaired_cases=repaired_cases,
        all_healthy=healthy_cases == len(reports) and bool(reports),
        cases=reports,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for reconciling priority normalization and audit snapshots."""
    parser = argparse.ArgumentParser(description="Audit and reconcile Demeter SQLite records")
    parser.add_argument("--db-path", type=Path, default=None, help="Existing SQLite DB path")
    parser.add_argument(
        "--apply-repairs",
        action="store_true",
        help="Repair drifted priority fields or missing decision snapshots in place",
    )
    args = parser.parse_args(argv)

    if args.db_path is not None:
        summary = reconcile_database(args.db_path, apply_repairs=args.apply_repairs)
    else:
        with TemporaryDirectory() as tmpdir:
            seeded = init_db(Path(tmpdir) / "reconcile.sqlite3")
            with get_connection(seeded) as conn:
                seed_default_cases(conn)
            summary = reconcile_database(seeded, apply_repairs=args.apply_repairs)

    print(json.dumps(asdict(summary), indent=2))
    return 0 if summary.all_healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
