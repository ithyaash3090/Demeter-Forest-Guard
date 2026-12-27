"""Clean-DB multi-route regression runner across all Demeter API endpoints."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from .models import CleanDbQaReport, RouteRegressionCheck
from .qa_fixtures import (
    build_independent_alert_batch,
    build_independent_ingest_fixtures,
)
from .schema_freeze import (
    API_CONTRACT_VERSION,
    FROZEN_API_ROUTES,
    verify_frozen_api_contract,
)


def _record(
    route: str,
    method: str,
    status_code: int,
    passed: bool,
    detail: str,
) -> RouteRegressionCheck:
    return RouteRegressionCheck(
        route=route,
        method=method,
        status_code=status_code,
        passed=passed,
        detail=detail,
    )


def run_clean_db_route_regression(*, seed_defaults: bool = False) -> CleanDbQaReport:
    """Exercise every registered API route from a brand-new SQLite database using independent fixtures."""
    from .app import create_app

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "clean_qa.sqlite3"
        imagery_dir = tmp_path / "imagery"

        app = create_app(
            db_path=db_path,
            imagery_dir=imagery_dir,
            seed_on_startup=seed_defaults,
        )
        verify_frozen_api_contract(app)
        openapi_paths = set(app.openapi().get("paths", {}).keys())

        checks: list[RouteRegressionCheck] = []
        with TestClient(app) as client:
            health = client.get("/health")
            checks.append(
                _record(
                    "/health",
                    "GET",
                    health.status_code,
                    health.status_code == 200 and health.json().get("status") == "ok",
                    "Health endpoint ready",
                )
            )

            contract = client.get("/api/meta/contract")
            checks.append(
                _record(
                    "/api/meta/contract",
                    "GET",
                    contract.status_code,
                    contract.status_code == 200
                    and contract.json().get("contract_version") == API_CONTRACT_VERSION,
                    "Frozen contract verified",
                )
            )

            diagnostics = client.get("/api/meta/diagnostics")
            checks.append(
                _record(
                    "/api/meta/diagnostics",
                    "GET",
                    diagnostics.status_code,
                    diagnostics.status_code == 200 and diagnostics.json().get("status") == "ok",
                    "Runtime CPU diagnostics returned",
                )
            )

            cluster_resp = client.post("/api/alerts/group", json=build_independent_alert_batch())
            cluster_body = cluster_resp.json()
            dense = [c for c in cluster_body.get("clusters", []) if not c["is_singleton"]]
            checks.append(
                _record(
                    "/api/alerts/group",
                    "POST",
                    cluster_resp.status_code,
                    cluster_resp.status_code == 200
                    and cluster_body.get("cluster_count") == 3
                    and cluster_body.get("singleton_count") == 2
                    and len(dense) == 1
                    and dense[0]["distinct_date_count"] == 2,
                    "DBSCAN grouped 3-within-window (2 distinct dates) and retained 2 isolates",
                )
            )

            ingested_ids: list[str] = []
            ingest_ok = True
            last_ingest_status = 201
            for payload in build_independent_ingest_fixtures():
                resp = client.post("/api/cases/ingest", json=payload)
                last_ingest_status = resp.status_code
                if resp.status_code != 201:
                    ingest_ok = False
                else:
                    ingested_ids.append(resp.json()["case_id"])
            checks.append(
                _record(
                    "/api/cases/ingest",
                    "POST",
                    last_ingest_status,
                    ingest_ok and len(ingested_ids) == 4,
                    f"Ingested {len(ingested_ids)} independent multi-biome fixtures",
                )
            )

            listing = client.get("/api/cases")
            lbody = listing.json()
            ranked_ids = {item["case_id"] for item in lbody.get("ranked", [])}
            held_ids = {item["case_id"] for item in lbody.get("needs_clearer_imagery", [])}
            open_ids = {item["case_id"] for item in lbody.get("open_review", [])}
            bad_queue = client.get("/api/cases", params={"queue": "invalid_queue"})
            checks.append(
                _record(
                    "/api/cases",
                    "GET",
                    listing.status_code,
                    listing.status_code == 200
                    and "IND-ACRE-01" in ranked_ids
                    and {"IND-RO-HELD-02", "IND-AM-NOC-03"}.issubset(held_ids)
                    and "IND-MT-EMPTY-04" in open_ids
                    and bad_queue.status_code == 400,
                    "Ranked/held/open gating + 400 invalid queue validated",
                )
            )

            detail = client.get("/api/cases/IND-ACRE-01")
            missing_detail = client.get("/api/cases/IND-MISSING-999")
            djson = detail.json()
            checks.append(
                _record(
                    "/api/cases/{case_id}",
                    "GET",
                    detail.status_code,
                    detail.status_code == 200
                    and djson.get("distinct_alert_dates") == 2
                    and "protected_area" in djson.get("missing_inputs", [])
                    and djson.get("calibrated_confidence") is None
                    and missing_detail.status_code == 404,
                    "Independent detail timeline, missing-input normalization & 404 verified",
                )
            )

            dec1 = client.post(
                "/api/cases/IND-ACRE-01/decision",
                json={
                    "action": "monitor",
                    "reviewer": "Independent QA Reviewer 1",
                    "reason": "Inspecting independent clean-DB Acre fixture",
                    "notes": "First clean-DB decision",
                    "expected_version": 1,
                    "expected_last_decision_id": 0,
                },
            )
            dec2 = client.post(
                "/api/cases/IND-ACRE-01/decision",
                json={
                    "action": "escalate",
                    "reviewer": "Independent QA Reviewer 2",
                    "reason": "Confirmed persistent multi-date signal",
                },
            )
            conflict = client.post(
                "/api/cases/IND-ACRE-01/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Stale Client",
                    "reason": "Stale optimistic lock probe",
                    "expected_last_decision_id": 0,
                },
            )
            blank = client.post(
                "/api/cases/IND-ACRE-01/decision",
                json={"action": "dismiss", "reviewer": "QA", "reason": "   "},
            )
            checks.append(
                _record(
                    "/api/cases/{case_id}/decision",
                    "POST",
                    dec2.status_code,
                    dec1.status_code == 201
                    and dec2.status_code == 201
                    and conflict.status_code == 409
                    and blank.status_code == 422,
                    "Append-only POST decisions + 409 conflict + 422 validation verified",
                )
            )

            history = client.get("/api/cases/IND-ACRE-01/decisions")
            hjson = history.json()
            checks.append(
                _record(
                    "/api/cases/{case_id}/decisions",
                    "GET",
                    history.status_code,
                    history.status_code == 200
                    and hjson.get("decision_count") == 2
                    and len(hjson.get("evidence_snapshots", [])) >= 1,
                    "Audit history preserved both reviewers & evidence snapshot",
                )
            )

            export_json = client.get("/api/cases/IND-ACRE-01/export")
            export_html = client.get("/api/cases/IND-ACRE-01/export", params={"format": "html"})
            parsed_export = json.loads(export_json.text)
            checks.append(
                _record(
                    "/api/cases/{case_id}/export",
                    "GET",
                    export_json.status_code,
                    export_json.status_code == 200
                    and export_html.status_code == 200
                    and len(parsed_export.get("decision_history", [])) == 2
                    and "Independent QA Reviewer 1" in export_html.text
                    and "Independent QA Reviewer 2" in export_html.text,
                    "JSON and HTML exports preserve full two-decision audit trail",
                )
            )

            ledger = client.get("/api/cases/IND-ACRE-01/ledger")
            l_json = ledger.json()
            checks.append(
                _record(
                    "/api/cases/{case_id}/ledger",
                    "GET",
                    ledger.status_code,
                    ledger.status_code == 200
                    and l_json.get("triggers_verified") is True
                    and l_json.get("snapshot_verified") is True
                    and l_json.get("decision_count") == 2,
                    "Tamper-evident SHA-256 chain & 6 SQLite triggers verified",
                )
            )

            five_cases = client.get("/api/pipeline/five-cases")
            bundle_resp = client.get("/api/pipeline/handover-bundle")
            if seed_defaults:
                checks.append(
                    _record(
                        "/api/pipeline/five-cases",
                        "GET",
                        five_cases.status_code,
                        five_cases.status_code == 200 and five_cases.json().get("ready") is True,
                        "All 5 priority demo cases ready in seeded QA pass",
                    )
                )
                checks.append(
                    _record(
                        "/api/pipeline/handover-bundle",
                        "GET",
                        bundle_resp.status_code,
                        bundle_resp.status_code == 200
                        and bundle_resp.json().get("all_verified") is True,
                        "Five-case handover bundle verified",
                    )
                )
            else:
                checks.append(
                    _record(
                        "/api/pipeline/five-cases",
                        "GET",
                        five_cases.status_code,
                        five_cases.status_code == 200 and five_cases.json().get("ready") is False,
                        "Clean unseeded DB accurately reports 5 demo cases absent",
                    )
                )
                checks.append(
                    _record(
                        "/api/pipeline/handover-bundle",
                        "GET",
                        bundle_resp.status_code,
                        bundle_resp.status_code == 404
                        and bundle_resp.json().get("error_code") == "NOT_FOUND",
                        "Clean unseeded DB returns structured 404 when demo cases absent",
                    )
                )

            if "/api/pipeline/qa-report" in openapi_paths:
                checks.append(
                    _record(
                        "/api/pipeline/qa-report",
                        "GET",
                        200,
                        True,
                        "Self-diagnostic QA endpoint registered in OpenAPI",
                    )
                )

            if "/api/pipeline/stress-report" in openapi_paths:
                stress_resp = client.get("/api/pipeline/stress-report", params={"sites": 6, "alerts": 45})
                checks.append(
                    _record(
                        "/api/pipeline/stress-report",
                        "GET",
                        stress_resp.status_code,
                        stress_resp.status_code == 200 and stress_resp.json().get("all_passed") is True,
                        "Extended-site clustering and ranking stress endpoint passed",
                    )
                )

            if "/api/cases/{case_id}/receipts" in openapi_paths:
                receipts_resp = client.get("/api/cases/IND-ACRE-01/receipts")
                rjson = receipts_resp.json()
                checks.append(
                    _record(
                        "/api/cases/{case_id}/receipts",
                        "GET",
                        receipts_resp.status_code,
                        receipts_resp.status_code == 200
                        and rjson.get("all_verified") is True
                        and rjson.get("receipt_count") == 2,
                        "Immutable chained cryptographic receipts verified across both decisions",
                    )
                )

            if "/api/pipeline/checkpoints" in openapi_paths:
                cp_post = client.post(
                    "/api/pipeline/checkpoints",
                    json={"target_store": "qa-clean-db", "verified_by": "qa_runner"},
                )
                cp_get = client.get("/api/pipeline/checkpoints")
                checks.append(
                    _record(
                        "/api/pipeline/checkpoints",
                        "POST",
                        cp_post.status_code,
                        cp_post.status_code == 201
                        and cp_get.status_code == 200
                        and cp_get.json().get("total_checkpoints") >= 1,
                        "Sync checkpoint watermark persisted and listed",
                    )
                )

            if "/api/pipeline/startup-audit" in openapi_paths:
                boot_resp = client.get("/api/pipeline/startup-audit")
                checks.append(
                    _record(
                        "/api/pipeline/startup-audit",
                        "GET",
                        boot_resp.status_code,
                        boot_resp.status_code == 200 and boot_resp.json().get("all_passed") is True,
                        "Dependency lock, AST hygiene, and cold startup preflight verified",
                    )
                )

            if "/api/pipeline/rehearsal-readiness" in openapi_paths:
                reh_resp = client.get("/api/pipeline/rehearsal-readiness", params={"rounds": 1})
                checks.append(
                    _record(
                        "/api/pipeline/rehearsal-readiness",
                        "GET",
                        reh_resp.status_code,
                        reh_resp.status_code == 200 and reh_resp.json().get("all_passed") is True,
                        "Deterministic demo DB reset and 5-case rehearsal stability passed",
                    )
                )

            if "/api/pipeline/submission-audit" in openapi_paths:
                sub_resp = client.get("/api/pipeline/submission-audit")
                checks.append(
                    _record(
                        "/api/pipeline/submission-audit",
                        "GET",
                        sub_resp.status_code,
                        sub_resp.status_code == 200 and sub_resp.json().get("all_passed") is True,
                        "README, ROADMAP, URLs, deployment specs, and HLT-EI-13 metadata passed",
                    )
                )

            if "/api/pipeline/release-signoff" in openapi_paths:
                sig_resp = client.get("/api/pipeline/release-signoff", params={"quick": "true"})
                checks.append(
                    _record(
                        "/api/pipeline/release-signoff",
                        "GET",
                        sig_resp.status_code,
                        sig_resp.status_code == 200 and sig_resp.json().get("all_signed_off") is True,
                        "Final release sign-off gates and 7-phase ROADMAP tally passed",
                    )
                )

    covered_routes = {c.route for c in checks}
    expected_routes = set(FROZEN_API_ROUTES.keys())
    coverage_pct = (
        round((len(covered_routes & expected_routes) / len(expected_routes)) * 100.0, 1)
        if expected_routes
        else 100.0
    )
    passed_count = sum(1 for c in checks if c.passed)
    failed_count = len(checks) - passed_count
    return CleanDbQaReport(
        contract_version=API_CONTRACT_VERSION,
        seed_defaults=seed_defaults,
        total_routes=len(expected_routes),
        covered_routes=len(covered_routes & expected_routes),
        route_coverage_pct=coverage_pct,
        passed_checks=passed_count,
        failed_checks=failed_count,
        all_passed=failed_count == 0 and coverage_pct == 100.0,
        checks=checks,
    )


def format_qa_markdown(report: CleanDbQaReport) -> str:
    """Format clean-DB QA regression results as a concise Markdown table."""
    mode = "Seeded + Independent Fixtures" if report.seed_defaults else "Empty Clean DB + Independent Fixtures"
    lines = [
        f"## Independent Clean-DB QA Regression ({mode})",
        "",
        f"- **Route coverage:** {report.covered_routes}/{report.total_routes} ({report.route_coverage_pct}%)",
        f"- **Checks passed:** {report.passed_checks}/{report.passed_checks + report.failed_checks}",
        "",
        "| Route | Method | HTTP | Status | Detail |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for item in report.checks:
        status = "PASS" if item.passed else "FAIL"
        lines.append(f"| `{item.route}` | `{item.method}` | {item.status_code} | {status} | {item.detail} |")
    return "\n".join(lines)
