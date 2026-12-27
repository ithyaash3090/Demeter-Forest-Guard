"""Automated Phase 5 acceptance test suite for clustering, gating, scoring, and exports."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from fastapi.testclient import TestClient

from .app import create_app
from .clustering import AlertPoint, group_alerts_dbscan
from .db import get_connection
from .evidence import evaluate_raw_counts
from .pipeline import evaluate_five_case_readiness
from .schema_freeze import API_CONTRACT_VERSION, verify_frozen_api_contract
from .scoring import compute_priority


@dataclass(frozen=True)
class AcceptanceCheckResult:
    """Outcome for a single automated Phase 5 acceptance criterion."""

    check_id: str
    category: str
    title: str
    passed: bool
    details: str


@dataclass(frozen=True)
class AcceptanceSuiteReport:
    """Aggregated Phase 5 acceptance run report across backend domains."""

    contract_version: str
    total_checks: int
    passed_checks: int
    failed_checks: int
    all_passed: bool
    checks: tuple[AcceptanceCheckResult, ...]


def _sample_grid() -> dict[str, object]:
    return {
        "crs": "EPSG:32721",
        "size": [256, 256],
        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
        "pixel_size_m": 10.0,
    }


def _check_dbscan_clustering(client: TestClient) -> AcceptanceCheckResult:
    points = [
        AlertPoint("P1", "GFW", "2026-06-01", -3.1000, -55.2000),
        AlertPoint("P2", "GFW", "2026-06-01", -3.1008, -55.2005),
        AlertPoint("P3", "PRODES", "2026-06-07", -3.1015, -55.2010),
        AlertPoint("LONE", "GFW", "2026-06-03", -4.5000, -54.0000),
    ]
    clusters = group_alerts_dbscan(points, radius_m=500.0, window_days=14)
    grouped = [c for c in clusters if not c.is_singleton]
    singletons = [c for c in clusters if c.is_singleton]
    api_resp = client.post(
        "/api/alerts/group",
        json={
            "alerts": [
                {
                    "source_alert_id": p.source_alert_id,
                    "source": p.source,
                    "alert_date": p.alert_date,
                    "latitude": p.latitude,
                    "longitude": p.longitude,
                }
                for p in points
            ]
        },
    )
    ok = (
        api_resp.status_code == 200
        and len(grouped) == 1
        and grouped[0].distinct_date_count == 2
        and len(grouped[0].alerts) == 3
        and len(singletons) == 1
        and singletons[0].alerts[0].source_alert_id == "LONE"
    )
    detail = (
        f"clusters={len(clusters)}, grouped_distinct_dates={grouped[0].distinct_date_count if grouped else 0}, "
        f"singletons={len(singletons)}, api_status={api_resp.status_code}"
    )
    return AcceptanceCheckResult(
        check_id="ACC-CLUSTER-01",
        category="clustering",
        title="DBSCAN 500m / 14-day grouping, singleton retention, and same-day dedup",
        passed=ok,
        details=detail,
    )


def _check_evidence_and_gating(client: TestClient) -> AcceptanceCheckResult:
    below_70 = evaluate_raw_counts(
        coverage_ab=0.699,
        coverage_followup=0.95,
        flagged=100,
        visible=95,
        persistent=80,
    )
    missing_c = evaluate_raw_counts(
        coverage_ab=0.92,
        coverage_followup=None,
        flagged=100,
        has_followup=False,
    )
    empty_mask = evaluate_raw_counts(
        coverage_ab=0.95,
        coverage_followup=0.95,
        flagged=0,
        visible=0,
        persistent=0,
    )
    listing = client.get("/api/cases").json()
    ranked_ids = {item["case_id"] for item in listing["ranked"]}
    held_ids = {item["case_id"] for item in listing["needs_clearer_imagery"]}
    open_ids = {item["case_id"] for item in listing["open_review"]}

    ok = (
        below_70.queue_state == "needs_clearer_imagery"
        and missing_c.queue_state == "needs_clearer_imagery"
        and empty_mask.queue_state == "open_review"
        and {"BR051", "BR012", "BR021", "SIM-CLEAR"}.issubset(ranked_ids)
        and {"para_hotspot_xingu", "SIM-CLOUD"}.issubset(held_ids)
        and "tumucumaque_pa" in open_ids
    )
    detail = (
        f"below_70={below_70.queue_state}, missing_c={missing_c.queue_state}, "
        f"empty_mask={empty_mask.queue_state}, queues={len(ranked_ids)}/{len(held_ids)}/{len(open_ids)}"
    )
    return AcceptanceCheckResult(
        check_id="ACC-GATE-02",
        category="gating",
        title="<70% / missing-C hold rules and empty-mask open_review routing",
        passed=ok,
        details=detail,
    )


def _check_scoring_and_confidence(client: TestClient) -> AcceptanceCheckResult:
    normalized = compute_priority(
        queue_state="ranked",
        change_strength=0.90,
        persistence=0.80,
        visible_pixels=250,
        distinct_alert_dates=3,
        protected_area_overlap=None,
    )
    held_score = compute_priority(
        queue_state="needs_clearer_imagery",
        change_strength=0.95,
        persistence=0.95,
        visible_pixels=400,
        distinct_alert_dates=3,
        protected_area_overlap=True,
    )
    sim_clear = client.get("/api/cases/SIM-CLEAR").json()
    ok = (
        normalized.raw_points == 71.0
        and normalized.available_max_points == 90.0
        and normalized.normalized_score == 78.9
        and "protected_area" in normalized.missing_inputs
        and not normalized.confidence_available
        and held_score.normalized_score is None
        and sim_clear["confidence_available"] is False
        and sim_clear["calibrated_confidence"] is None
    )
    detail = (
        f"raw={normalized.raw_points}/{normalized.available_max_points}, "
        f"normalized={normalized.normalized_score}, confidence_available={sim_clear['confidence_available']}"
    )
    return AcceptanceCheckResult(
        check_id="ACC-SCORE-03",
        category="scoring",
        title="100-pt priority missing-input normalization (71/90 -> 78.9) and confidence guardrails",
        passed=ok,
        details=detail,
    )


def _check_temporal_and_grid_validation(client: TestClient) -> AcceptanceCheckResult:
    grid = _sample_grid()
    inverted_payload = {
        "case_id": "ACC-INV-DATE",
        "site_id": "ACC-INV-DATE",
        "title": "Inverted timeline validation probe",
        "source": "Sentinel-2 L2A",
        "source_id": "ACC-SRC-01",
        "version": 1,
        "alert_date": "2025-07-10",
        "latitude": -3.1,
        "longitude": -55.2,
        "metrics": {
            "coverage_ab": 0.95,
            "coverage_followup": 0.90,
            "persistence": 0.85,
            "flagged": 100,
            "visible": 90,
            "persistent": 76,
            "state": "eligible",
        },
        "frames": [
            {"role": "A", "acquired": "2024-07-01", "grid": dict(grid), "image": "A.png", "valid": "A-v.png"},
            {"role": "B", "acquired": "2024-06-01", "grid": dict(grid), "image": "B.png", "valid": "B-v.png"},
            {"role": "C", "acquired": "2026-07-01", "grid": dict(grid), "image": "C.png", "valid": "C-v.png"},
        ],
    }
    bad_date_resp = client.post("/api/cases/ingest", json=inverted_payload)

    bad_grid_payload = json.loads(json.dumps(inverted_payload))
    bad_grid_payload["case_id"] = "ACC-BAD-GRID"
    bad_grid_payload["frames"][1]["acquired"] = "2025-07-01"
    bad_grid_payload["frames"][2]["grid"]["crs"] = "EPSG:32722"
    bad_grid_resp = client.post("/api/cases/ingest", json=bad_grid_payload)

    br021 = client.get("/api/cases/BR021").json()
    acq_dates = [frame["acquired"] for frame in br021["frames"]]
    alert_dates = [alert["alert_date"] for alert in br021["alerts"]]
    distinct_from_acq = all(d not in acq_dates for d in alert_dates)

    ok = (
        bad_date_resp.status_code == 422
        and bad_grid_resp.status_code == 422
        and distinct_from_acq
        and len(br021["dates_summary"]["alert_dates"]) >= 2
    )
    detail = (
        f"bad_date_status={bad_date_resp.status_code}, bad_grid_status={bad_grid_resp.status_code}, "
        f"distinct_alert_vs_acq={distinct_from_acq}"
    )
    return AcceptanceCheckResult(
        check_id="ACC-VALID-04",
        category="validation",
        title="A < B < C ordering, CRS/grid alignment rejection, and distinct alert vs image dates",
        passed=ok,
        details=detail,
    )


def _check_decisions_readiness_and_exports(
    db_path: Path,
    imagery_dir: Path,
    client: TestClient,
) -> AcceptanceCheckResult:
    d1 = client.post(
        "/api/cases/BR021/decision",
        json={
            "action": "monitor",
            "reviewer": "Acceptance QA 1",
            "reason": "Paired alerts inside acceptance check",
            "notes": "Pass 1",
        },
    )
    d2 = client.post(
        "/api/cases/BR021/decision",
        json={
            "action": "dismiss",
            "reviewer": "Acceptance QA 2",
            "reason": "Change outside the grove",
            "notes": "Pass 2",
        },
    )

    reloaded_app = create_app(db_path=db_path, imagery_dir=imagery_dir)
    verify_frozen_api_contract(reloaded_app)
    reloaded = TestClient(reloaded_app)

    detail_json = reloaded.get("/api/cases/BR021").json()
    audit_json = reloaded.get("/api/cases/BR021/decisions").json()
    export_json = json.loads(reloaded.get("/api/cases/BR021/export").text)
    export_html = reloaded.get("/api/cases/BR021/export", params={"format": "html"}).text

    with get_connection(db_path) as conn:
        readiness = evaluate_five_case_readiness(conn)

    decisions = detail_json["decisions"]
    ok = (
        d1.status_code == 201
        and d2.status_code == 201
        and len(decisions) >= 2
        and decisions[-2]["reviewer"] == "Acceptance QA 1"
        and decisions[-1]["reviewer"] == "Acceptance QA 2"
        and audit_json["decisions"] == decisions
        and export_json["decision_history"] == decisions
        and "Change outside the grove" in export_html
        and "Acceptance QA 1" in export_html
        and len(readiness) == 5
        and all(item.queue_matches and item.export_ready for item in readiness)
    )
    detail = (
        f"decisions={len(decisions)}, five_case_ready={sum(1 for r in readiness if r.queue_matches and r.export_ready)}/5, "
        f"html_bytes={len(export_html)}"
    )
    return AcceptanceCheckResult(
        check_id="ACC-EXPORT-05",
        category="exports",
        title="Append-only multi-decision persistence, 5-case readiness, and JSON/HTML export parity",
        passed=ok,
        details=detail,
    )


def run_acceptance_suite(
    db_path: Path | str | None = None,
    imagery_dir: Path | str | None = None,
) -> AcceptanceSuiteReport:
    """Execute the full automated backend acceptance suite and return structured results."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        resolved_db = Path(db_path) if db_path is not None else tmp_root / "acceptance.sqlite3"
        resolved_imagery = Path(imagery_dir) if imagery_dir is not None else tmp_root / "imagery"

        app = create_app(db_path=resolved_db, imagery_dir=resolved_imagery)
        verify_frozen_api_contract(app)
        with TestClient(app) as client:
            checks = (
                _check_dbscan_clustering(client),
                _check_evidence_and_gating(client),
                _check_scoring_and_confidence(client),
                _check_temporal_and_grid_validation(client),
                _check_decisions_readiness_and_exports(resolved_db, resolved_imagery, client),
            )

    passed_count = sum(1 for item in checks if item.passed)
    failed_count = len(checks) - passed_count
    return AcceptanceSuiteReport(
        contract_version=API_CONTRACT_VERSION,
        total_checks=len(checks),
        passed_checks=passed_count,
        failed_checks=failed_count,
        all_passed=failed_count == 0,
        checks=checks,
    )


def format_acceptance_markdown(report: AcceptanceSuiteReport) -> str:
    """Render an acceptance suite report as a concise Markdown summary table."""
    lines = [
        f"## Phase 5 Acceptance Suite (`{report.contract_version}`)",
        "",
        f"- **Summary:** {report.passed_checks}/{report.total_checks} checks passed",
        "",
        "| Check ID | Category | Status | Details |",
        "| --- | --- | --- | --- |",
    ]
    for item in report.checks:
        status = "PASS" if item.passed else "FAIL"
        lines.append(f"| `{item.check_id}` | {item.category} | {status} | {item.details} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to run automated Phase 5 acceptance verification."""
    parser = argparse.ArgumentParser(description="Run Demeter Phase 5 automated acceptance suite")
    parser.add_argument("--markdown", action="store_true", help="Print report formatted as Markdown")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON report")
    args = parser.parse_args(argv)

    report = run_acceptance_suite()
    if args.markdown and not args.json:
        print(format_acceptance_markdown(report))
    else:
        print(json.dumps(asdict(report), indent=2))
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
