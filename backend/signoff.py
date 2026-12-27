"""Final release readiness verifier aggregating all 7 backend phases and 28 task gates."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from .db import get_connection, init_db
from .hygiene import run_reproducible_startup_check, verify_all_schema_triggers
from .models import FinalReleaseSignoffReport, ReleaseGateCheck
from .rehearsal import run_rehearsal_stability_probe
from .schema_freeze import API_CONTRACT_VERSION, verify_frozen_api_contract
from .stress_test import run_ranking_stability_stress_test
from .submission_audit import run_submission_audit

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RELEASE_TAG = "v1.0.0"


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def count_completed_lead_phases(roadmap_path: Path = REPO_ROOT / "ROADMAP.md") -> int:
    """Count how many phases (1..7) report `Ithyaash (4/4` in ROADMAP.md."""
    if not roadmap_path.is_file():
        return 0
    text = roadmap_path.read_text(encoding="utf-8")
    completed = 0
    for phase in range(1, 8):
        pattern = re.compile(rf"Phase\s+{phase}\s+PRs\s+completed:\s+[^\n]*Ithyaash\s*\(4/4", re.IGNORECASE)
        if pattern.search(text):
            completed += 1
    return completed


def run_final_release_signoff(
    *,
    release_tag: str = DEFAULT_RELEASE_TAG,
    quick: bool = False,
    record_conn: sqlite3.Connection | None = None,
) -> FinalReleaseSignoffReport:
    """Execute end-to-end verification across all 7 backend phases and record sign-off."""
    from .acceptance import run_acceptance_suite
    from .app import create_app
    from .docs_exporter import audit_openapi_metadata

    app = create_app(seed_on_startup=False)
    verified_contract = verify_frozen_api_contract(app)
    openapi_sha = verified_contract["openapi_sha256"]

    gates: list[ReleaseGateCheck] = [
        ReleaseGateCheck(
            gate_id="REL-CONTRACT-01",
            phase="Phase 4 · Freeze",
            passed=len(openapi_sha) == 64,
            detail=f"Frozen OpenAPI schema v{verified_contract['contract_version']} verified",
        )
    ]

    if record_conn is not None:
        triggers_ok, trigger_count = verify_all_schema_triggers(record_conn)
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = init_db(Path(tmpdir) / "signoff_check.sqlite3")
            with get_connection(temp_db) as conn:
                triggers_ok, trigger_count = verify_all_schema_triggers(conn)
    gates.append(
        ReleaseGateCheck(
            gate_id="REL-TRIGGERS-02",
            phase="Phase 1/6/7 · SQLite",
            passed=triggers_ok,
            detail=f"{trigger_count} append-only SQLite triggers active",
        )
    )

    startup = run_reproducible_startup_check()
    gates.append(
        ReleaseGateCheck(
            gate_id="REL-STARTUP-03",
            phase="Phase 7 · Hygiene",
            passed=startup.all_passed,
            detail=f"Locked deps={startup.dependencies_locked}, AST clean={startup.backend_ast_clean}, boot={startup.cold_boot_ms}ms",
        )
    )

    openapi_audit = audit_openapi_metadata()
    gates.append(
        ReleaseGateCheck(
            gate_id="REL-OPENAPI-04",
            phase="Phase 6 · Docs",
            passed=not openapi_audit.missing_descriptions and openapi_audit.doc_synced,
            detail=f"Routes={openapi_audit.documented_routes}/{openapi_audit.total_routes}, doc_synced={openapi_audit.doc_synced}",
        )
    )

    submission = run_submission_audit()
    gates.append(
        ReleaseGateCheck(
            gate_id="REL-SUBMISSION-05",
            phase="Phase 7 · Audit",
            passed=submission.all_passed,
            detail=f"Checks={submission.passed_checks}/{submission.total_checks}, broken_links={len(submission.broken_links)}",
        )
    )

    lead_phases = count_completed_lead_phases()
    roadmap_ok = lead_phases == 7
    gates.append(
        ReleaseGateCheck(
            gate_id="REL-ROADMAP-06",
            phase="Phase 7 · Sign-Off",
            passed=roadmap_ok,
            detail=f"Ithyaash 4/4 phases recorded in ROADMAP.md: {lead_phases}/7 (28 tasks)",
        )
    )

    if not quick:
        acceptance = run_acceptance_suite()
        gates.append(
            ReleaseGateCheck(
                gate_id="REL-ACCEPT-07",
                phase="Phase 5 · Acceptance",
                passed=acceptance.all_passed,
                detail=f"Acceptance checks={acceptance.passed_checks}/{acceptance.total_checks}",
            )
        )

        stress = run_ranking_stability_stress_test(site_count=12, alert_count=120)
        gates.append(
            ReleaseGateCheck(
                gate_id="REL-STRESS-08",
                phase="Phase 6 · Stress",
                passed=stress.all_passed,
                detail=f"5-case={stress.five_cases_passed_first}, ranking_det={stress.ranked_order_deterministic}, dbscan_inv={stress.clustering.permutation_invariant}",
            )
        )

        rehearsal = run_rehearsal_stability_probe(rounds=2)
        gates.append(
            ReleaseGateCheck(
                gate_id="REL-REHEARSAL-09",
                phase="Phase 7 · Rehearsal",
                passed=rehearsal.all_passed,
                detail=f"Det reset={rehearsal.deterministic_reset_verified}, clean restore={rehearsal.reset_after_rehearsal_clean}",
            )
        )

    passed_count = sum(1 for g in gates if g.passed)
    failed_count = len(gates) - passed_count
    all_signed_off = failed_count == 0

    if record_conn is not None and not quick:
        record_conn.execute(
            """
            INSERT INTO release_signoffs (
                release_tag, contract_version, openapi_sha256, trigger_count,
                gates_passed, total_gates, signed_off, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                release_tag,
                API_CONTRACT_VERSION,
                openapi_sha,
                trigger_count,
                passed_count,
                len(gates),
                1 if all_signed_off else 0,
                _now_iso(),
            ),
        )

    return FinalReleaseSignoffReport(
        release_tag=release_tag,
        contract_version=API_CONTRACT_VERSION,
        openapi_sha256=openapi_sha,
        phases_completed_for_lead=lead_phases,
        planned_tasks_per_member=28,
        trigger_count=trigger_count,
        total_gates=len(gates),
        passed_gates=passed_count,
        failed_gates=failed_count,
        all_signed_off=all_signed_off,
        gates=gates,
    )


def format_signoff_markdown(report: FinalReleaseSignoffReport) -> str:
    """Format final release sign-off status as Markdown."""
    lines = [
        f"## Demeter Final Backend Sign-Off (`{report.release_tag}`)",
        "",
        f"- **Team Lead Phases Verified (`ROADMAP.md`):** {report.phases_completed_for_lead}/7 ({report.phases_completed_for_lead * 4}/{report.planned_tasks_per_member} tasks)",
        f"- **SQLite Immutability Triggers:** {report.trigger_count}",
        f"- **Verification Gates Passed:** {report.passed_gates}/{report.total_gates}",
        f"- **Release Signed Off:** {report.all_signed_off}",
        "",
        "| Gate ID | Phase | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for g in report.gates:
        lines.append(f"| `{g.gate_id}` | {g.phase} | {'PASS' if g.passed else 'FAIL'} | {g.detail} |")
    return "\n".join(lines)
