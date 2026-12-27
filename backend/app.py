"""FastAPI application for Demeter - Forest Guard."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse

from .archive import add_archive
from .clustering import AlertPoint, group_alerts_dbscan
from .db import (
    DecisionConflictError,
    get_case_detail,
    get_connection,
    get_decision_audit_history,
    init_db,
    list_case_predictions,
    list_cases,
    list_reviewer_feedback,
    record_case_prediction,
    record_decision,
    record_reviewer_feedback,
    seed_default_cases,
)
from .diagnostics import configure_cors, get_live_runtime_diagnostics
from .error_handlers import register_error_handlers
from .exports import build_case_export, render_case_handover_html, safe_export_stem
from .external_alerts import (
    FEED_PERMISSIONS,
    fetch_with_retry_and_credentials,
    list_case_external_alerts,
    normalize_deter_record,
    normalize_glad_radd_record,
    reconcile_external_alerts,
)
from .hygiene import run_reproducible_startup_check
from .ledger import build_five_case_handover_bundle, record_and_verify_case_ledger
from .models import (
    AlertClusterSummary,
    AlertGroupRequest,
    AlertGroupResponse,
    CaseDetailResponse,
    CaseExportResponse,
    CaseIngestRequest,
    CaseLedgerIntegrityResponse,
    CasePredictionCreateRequest,
    CasePredictionRecord,
    CaseReceiptAuditResponse,
    CasesListResponse,
    CleanDbQaReport,
    DecisionAuditHistoryResponse,
    DecisionCreateRequest,
    DecisionRecord,
    ExternalAlertImportRequest,
    ExternalAlertImportResponse,
    FinalReleaseSignoffReport,
    FiveCasesReadinessResponse,
    FiveCaseStatusItem,
    FrozenApiContractResponse,
    HandoverManifestBundleResponse,
    RankingStressReport,
    RehearsalStabilityReport,
    ReviewerFeedbackRecord,
    ReviewerFeedbackRequest,
    RuntimeDiagnosticsResponse,
    SourceAlertRecord,
    StartupPreflightReport,
    SubmissionAuditReport,
    SyncCheckpointListResponse,
    SyncCheckpointRecord,
    SyncCheckpointRequest,
)
from .operations import evaluate_feed_freshness
from .pipeline import evaluate_five_case_readiness, ingest_case_payload
from .qa_runner import run_clean_db_route_regression
from .receipts import (
    list_sync_checkpoints,
    record_sync_checkpoint,
    verify_case_receipt_chain,
)
from .rehearsal import run_rehearsal_stability_probe
from .schema_freeze import API_CONTRACT_VERSION, get_frozen_contract_summary
from .signoff import run_final_release_signoff
from .stress_test import run_ranking_stability_stress_test
from .submission_audit import run_submission_audit

OPENAPI_TAGS = [
    {"name": "health", "description": "Service liveness and storage readiness probes."},
    {"name": "meta", "description": "Frozen API contract metadata and CPU/CORS runtime diagnostics."},
    {"name": "clustering", "description": "Spatial-temporal DBSCAN grouping (500 m, 14 days)."},
    {"name": "cases", "description": "Case listing, ingestion, detail inspection, and queue routing."},
    {"name": "decisions", "description": "Append-only human triage decisions and tamper-evident audit ledger."},
    {"name": "exports", "description": "Reproducible JSON and CSP-hardened HTML handover reports."},
    {"name": "pipeline", "description": "Five-case wiring readiness, handover bundles, and clean-DB QA diagnostics."},
]


def _ensure_initialized(app: FastAPI) -> Path:
    db_path = Path(app.state.db_path)
    if not app.state.db_initialized:
        init_db(db_path)
        if app.state.seed_on_startup:
            with get_connection(db_path) as conn:
                conn.execute('BEGIN IMMEDIATE')
                seed_default_cases(conn, imagery_dir=app.state.imagery_dir)
                if app.state.include_archive:
                    add_archive(conn)
        app.state.db_initialized = True
    return db_path


def create_app(
    db_path: Path | str | None = None,
    imagery_dir: Path | str | None = None,
    seed_on_startup: bool = True,
    allowed_origins: list[str] | None = None,
    include_archive: bool = False,
) -> FastAPI:
    """Create and configure the Demeter - Forest Guard FastAPI application."""
    app = FastAPI(
        title="Demeter - Forest Guard API",
        version=API_CONTRACT_VERSION,
        summary="Forest-cover alert triage, temporal persistence verification, and audit ledger API.",
        description=(
            "FastAPI + SQLite triage backend keeping source IDs, alert dates, acquisition dates (A < B < C), "
            "and evidence versions distinct. Never auto-dismisses alerts or overwrites prior reviewer decisions."
        ),
        openapi_tags=OPENAPI_TAGS,
        contact={"name": "Team Texperts (HLT-EI-13)"},
    )
    app.state.db_path = Path(db_path) if db_path is not None else Path("build/demeter.sqlite3")
    app.state.imagery_dir = Path(imagery_dir) if imagery_dir is not None else None
    app.state.seed_on_startup = seed_on_startup
    app.state.include_archive = include_archive
    app.state.db_initialized = False

    configure_cors(app, allowed_origins=allowed_origins)
    register_error_handlers(app)

    @app.get("/health", tags=["health"], summary="Check backend liveness")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "demeter-forest-guard"}

    @app.get(
        "/api/meta/contract",
        response_model=FrozenApiContractResponse,
        tags=["meta"],
        summary="Inspect frozen API contract and OpenAPI SHA-256 digest",
    )
    def get_api_contract() -> FrozenApiContractResponse:
        return FrozenApiContractResponse(**get_frozen_contract_summary(app))

    @app.get(
        "/api/meta/diagnostics",
        response_model=RuntimeDiagnosticsResponse,
        tags=["meta"],
        summary="Inspect CPU runtime, CORS origins, and SQLite footprint",
    )
    def get_runtime_diagnostics() -> RuntimeDiagnosticsResponse:
        db = _ensure_initialized(app)
        return RuntimeDiagnosticsResponse(**get_live_runtime_diagnostics(app, db))

    @app.post(
        "/api/alerts/group",
        response_model=AlertGroupResponse,
        tags=["clustering"],
        summary="Cluster alerts via spatial-temporal DBSCAN (500 m, 14 days)",
        responses={422: {"description": "Malformed coordinates or invalid DBSCAN window"}},
    )
    def group_alerts(payload: AlertGroupRequest) -> AlertGroupResponse:
        points = [
            AlertPoint(
                source_alert_id=item.source_alert_id,
                source=item.source,
                alert_date=item.alert_date.isoformat(),
                latitude=item.latitude,
                longitude=item.longitude,
                changed_pixels=item.changed_pixels,
                ndvi_drop=item.ndvi_drop,
                site_id=item.site_id,
            )
            for item in payload.alerts
        ]
        clusters = group_alerts_dbscan(
            points,
            radius_m=payload.radius_m,
            window_days=payload.window_days,
        )
        summaries = [
            AlertClusterSummary(
                cluster_id=cluster.cluster_id,
                alerts=[
                    SourceAlertRecord(
                        source_alert_id=a.source_alert_id,
                        source=a.source,
                        alert_date=a.alert_date,
                        latitude=a.latitude,
                        longitude=a.longitude,
                        changed_pixels=a.changed_pixels,
                        ndvi_drop=a.ndvi_drop,
                    )
                    for a in cluster.alerts
                ],
                distinct_dates=list(cluster.distinct_dates),
                distinct_date_count=cluster.distinct_date_count,
                center_lat=cluster.center_lat,
                center_lon=cluster.center_lon,
                first_alert_date=cluster.first_alert_date,
                last_alert_date=cluster.last_alert_date,
                is_singleton=cluster.is_singleton,
            )
            for cluster in clusters
        ]
        return AlertGroupResponse(
            clusters=summaries,
            total_alerts=len(payload.alerts),
            cluster_count=len(summaries),
            singleton_count=sum(1 for c in summaries if c.is_singleton),
        )

    @app.get(
        "/api/cases",
        response_model=CasesListResponse,
        tags=["cases"],
        summary="List cases partitioned into ranked, needs_clearer_imagery, and open_review queues",
        responses={400: {"description": "Invalid queue filter value"}},
    )
    def get_cases(queue: str | None = Query(default=None)) -> CasesListResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                return list_cases(conn, queue=queue)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/cases/ingest",
        response_model=CaseDetailResponse,
        status_code=201,
        tags=["cases"],
        summary="Ingest and validate a three-date case payload with grid alignment checks",
        responses={422: {"description": "Invalid frame order, misaligned raster grid, or schema error"}},
    )
    def ingest_case(payload: CaseIngestRequest) -> CaseDetailResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                return ingest_case_payload(conn, payload.model_dump(mode="json"))
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(
        "/api/pipeline/five-cases",
        response_model=FiveCasesReadinessResponse,
        tags=["pipeline"],
        summary="Verify readiness of all five evaluation demo cases",
    )
    def get_five_cases_readiness() -> FiveCasesReadinessResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            statuses = evaluate_five_case_readiness(conn)
        items = [
            FiveCaseStatusItem(
                case_id=s.case_id,
                expected_queue=s.expected_queue,
                actual_queue=s.actual_queue,
                queue_matches=s.queue_matches,
                frame_count=s.frame_count,
                alert_count=s.alert_count,
                distinct_alert_dates=s.distinct_alert_dates,
                priority_score=s.priority_score,
                confidence_available=s.confidence_available,
                export_ready=s.export_ready,
            )
            for s in statuses
        ]
        return FiveCasesReadinessResponse(
            ready=all(item.queue_matches and item.export_ready for item in items),
            cases=items,
        )

    @app.get(
        "/api/pipeline/handover-bundle",
        response_model=HandoverManifestBundleResponse,
        tags=["pipeline"],
        summary="Generate verified SHA-256 manifest bundle across the five demo cases",
        responses={404: {"description": "Required demo case missing from database"}},
    )
    def get_handover_bundle() -> HandoverManifestBundleResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                return build_five_case_handover_bundle(conn)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(
        "/api/pipeline/qa-report",
        response_model=CleanDbQaReport,
        tags=["pipeline"],
        summary="Run clean-DB multi-route regression checks using independent fixtures",
    )
    def get_clean_db_qa_report(seed_defaults: bool = Query(default=False)) -> CleanDbQaReport:
        return run_clean_db_route_regression(seed_defaults=seed_defaults)

    @app.get(
        "/api/pipeline/stress-report",
        response_model=RankingStressReport,
        tags=["pipeline"],
        summary="Stress-test DBSCAN clustering and multi-site ranking stability after 5 cases pass",
    )
    def get_stress_report(
        sites: int = Query(default=12, ge=4, le=40),
        alerts: int = Query(default=120, ge=20, le=500),
    ) -> RankingStressReport:
        return run_ranking_stability_stress_test(site_count=sites, alert_count=alerts)

    @app.get(
        "/api/pipeline/checkpoints",
        response_model=SyncCheckpointListResponse,
        tags=["pipeline"],
        summary="List immutable database replication and blob sync checkpoints",
    )
    def get_sync_checkpoints() -> SyncCheckpointListResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return list_sync_checkpoints(conn)

    @app.post(
        "/api/pipeline/checkpoints",
        response_model=SyncCheckpointRecord,
        status_code=201,
        tags=["pipeline"],
        summary="Record an immutable database sync checkpoint watermark",
        responses={422: {"description": "Blank store or verifier metadata"}},
    )
    def create_sync_checkpoint(payload: SyncCheckpointRequest) -> SyncCheckpointRecord:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return record_sync_checkpoint(
                conn,
                target_store=payload.target_store,
                verified_by=payload.verified_by,
                db_path=db,
            )

    @app.get(
        "/api/pipeline/startup-audit",
        response_model=StartupPreflightReport,
        tags=["pipeline"],
        summary="Verify dependency lock bounds, AST hygiene, and reproducible cold startup",
    )
    def get_startup_audit() -> StartupPreflightReport:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return run_reproducible_startup_check(record_conn=conn)

    @app.get(
        "/api/pipeline/rehearsal-readiness",
        response_model=RehearsalStabilityReport,
        tags=["pipeline"],
        summary="Verify deterministic demo DB reset and 5-case live walkthrough stability",
    )
    def get_rehearsal_readiness(rounds: int = Query(default=2, ge=1, le=5)) -> RehearsalStabilityReport:
        return run_rehearsal_stability_probe(rounds=rounds)

    @app.get(
        "/api/pipeline/submission-audit",
        response_model=SubmissionAuditReport,
        tags=["pipeline"],
        summary="Verify README, ROADMAP, deployment configs, URLs, and Team Texperts metadata",
    )
    def get_submission_audit() -> SubmissionAuditReport:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return run_submission_audit(record_conn=conn)

    @app.get(
        "/api/pipeline/release-signoff",
        response_model=FinalReleaseSignoffReport,
        tags=["pipeline"],
        summary="Verify all 7 phases, 28 backend task gates, and record release sign-off",
    )
    def get_release_signoff(
        release_tag: str = Query(default="v1.0.0"),
        quick: bool = Query(default=False),
    ) -> FinalReleaseSignoffReport:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return run_final_release_signoff(
                release_tag=release_tag,
                quick=quick,
                record_conn=conn,
            )

    @app.get(
        "/api/cases/{case_id}/receipts",
        response_model=CaseReceiptAuditResponse,
        tags=["decisions"],
        summary="Verify immutable chained cryptographic receipts for case decisions",
        responses={404: {"description": "Case not found"}},
    )
    def get_case_receipts(case_id: str) -> CaseReceiptAuditResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            report = verify_case_receipt_chain(conn, case_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return report

    @app.get(
        "/api/cases/{case_id}/ledger",
        response_model=CaseLedgerIntegrityResponse,
        tags=["decisions"],
        summary="Inspect tamper-evident SHA-256 decision chain and SQLite triggers",
        responses={404: {"description": "Case not found"}},
    )
    def get_case_ledger(case_id: str) -> CaseLedgerIntegrityResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            ledger = record_and_verify_case_ledger(conn, case_id, persist_manifest=True)
        if ledger is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return ledger

    @app.get(
        "/api/cases/{case_id}",
        response_model=CaseDetailResponse,
        tags=["cases"],
        summary="Inspect full case evidence, priority breakdown, timeline, and decisions",
        responses={404: {"description": "Case not found"}},
    )
    def get_case(case_id: str) -> CaseDetailResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            case = get_case_detail(conn, case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return case

    @app.get(
        "/api/cases/{case_id}/decisions",
        response_model=DecisionAuditHistoryResponse,
        tags=["decisions"],
        summary="Fetch chronological append-only decision history and evidence snapshots",
        responses={404: {"description": "Case not found"}},
    )
    def get_case_decisions(case_id: str) -> DecisionAuditHistoryResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            history = get_decision_audit_history(conn, case_id)
        if history is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return history

    @app.post(
        "/api/cases/{case_id}/decision",
        response_model=DecisionRecord,
        status_code=201,
        tags=["decisions"],
        summary="Append a reviewer decision without overwriting prior history or evidence",
        responses={
            404: {"description": "Case not found"},
            409: {"description": "Optimistic lock version or latest decision conflict"},
            422: {"description": "Missing reason/reviewer or invalid action"},
        },
    )
    def post_decision(case_id: str, payload: DecisionCreateRequest) -> DecisionRecord:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                decision = record_decision(conn, case_id, payload)
            except DecisionConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        if decision is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return decision

    @app.get(
        "/api/cases/{case_id}/export",
        response_model=CaseExportResponse,
        tags=["exports"],
        summary="Export reproducible JSON or standalone HTML handover report",
        responses={404: {"description": "Case not found"}, 422: {"description": "Unsupported format"}},
    )
    def export_case(
        case_id: str,
        format: Literal["json", "html"] = Query(default="json"),
    ) -> Response:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            case = get_case_detail(conn, case_id)
            if case is None:
                raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
            feedback = list_reviewer_feedback(conn, case_id)
            predictions = list_case_predictions(conn, case_id)

        payload = build_case_export(
            case,
            reviewer_feedback=feedback,
            predictions=predictions,
        )
        safe_stem = safe_export_stem(case.case_id)
        if format == "html":
            html_doc = render_case_handover_html(payload)
            return HTMLResponse(
                content=html_doc,
                headers={
                    "Content-Disposition": f'inline; filename="{safe_stem}-handover.html"'
                },
            )
        return Response(
            content=payload.model_dump_json(indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'inline; filename="{safe_stem}-handover.json"'
            },
        )

    @app.post(
        "/api/cases/{case_id}/predictions",
        response_model=CasePredictionRecord,
        status_code=201,
        tags=["cases"],
        summary="Attach a versioned model prediction without altering imagery evidence or decisions",
        responses={404: {"description": "Case not found"}, 409: {"description": "Evidence version conflict"}},
    )
    def post_case_prediction(case_id: str, payload: CasePredictionCreateRequest) -> CasePredictionRecord:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                saved = record_case_prediction(conn, case_id, payload)
            except DecisionConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        if saved is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return saved

    @app.get(
        "/api/cases/{case_id}/predictions",
        response_model=list[CasePredictionRecord],
        tags=["cases"],
        summary="List stored model predictions separately from imagery observations",
    )
    def get_case_predictions(case_id: str) -> list[CasePredictionRecord]:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return list_case_predictions(conn, case_id)

    @app.post(
        "/api/alerts/external/import",
        response_model=ExternalAlertImportResponse,
        tags=["clustering"],
        summary="Reconcile INPE DETER, GLAD, or RADD alerts idempotently with revision history",
    )
    def import_external_alerts(payload: ExternalAlertImportRequest) -> ExternalAlertImportResponse:
        fetch_outcome = fetch_with_retry_and_credentials(
            feed_name=payload.feed_name,
            api_key=payload.api_key,
            fetcher=lambda: payload.records,
        )
        if fetch_outcome["status"] != "ok":
            return ExternalAlertImportResponse(
                feed_name=payload.feed_name,
                status=fetch_outcome["status"],
                inserted=0,
                revised=0,
                unchanged=0,
                total_processed=0,
                provider_permission=fetch_outcome["provider_permission"],
                error=fetch_outcome["error"],
            )
        normalized = [
            normalize_deter_record(rec, case_id=payload.case_id)
            if payload.feed_name == "INPE_DETER"
            else normalize_glad_radd_record(payload.feed_name, rec, case_id=payload.case_id)
            for rec in fetch_outcome["records"]
        ]
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            counts = reconcile_external_alerts(conn, normalized)
        return ExternalAlertImportResponse(
            feed_name=payload.feed_name,
            status="ok",
            inserted=counts["inserted"],
            revised=counts["revised"],
            unchanged=counts["unchanged"],
            total_processed=counts["total_processed"],
            provider_permission=FEED_PERMISSIONS[payload.feed_name],
            error=None,
        )

    @app.get(
        "/api/cases/{case_id}/external-alerts",
        tags=["clustering"],
        summary="Read reconciled INPE DETER, GLAD, and RADD external alerts for a case",
    )
    def get_case_external_alerts(case_id: str) -> list[dict]:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return list_case_external_alerts(conn, case_id)

    @app.get(
        "/api/pipeline/operations-status",
        tags=["pipeline"],
        summary="Check resumable feed refresh cursors, blocked feeds, and stale-feed alerts",
    )
    def get_operations_status(stale_after_hours: int = Query(default=24, ge=1)) -> dict:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return evaluate_feed_freshness(conn, stale_after_hours=stale_after_hours)

    @app.post(
        "/api/cases/{case_id}/feedback",
        response_model=ReviewerFeedbackRecord,
        status_code=201,
        tags=["decisions"],
        summary="Record reviewer impression separate from ML training labels",
        responses={404: {"description": "Case not found"}},
    )
    def post_case_feedback(case_id: str, payload: ReviewerFeedbackRequest) -> ReviewerFeedbackRecord:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            saved = record_reviewer_feedback(conn, case_id, payload)
        if saved is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return saved

    @app.get(
        "/api/cases/{case_id}/feedback",
        response_model=list[ReviewerFeedbackRecord],
        tags=["decisions"],
        summary="List reviewer corrections kept strictly separate from training labels",
    )
    def get_case_feedback(case_id: str) -> list[ReviewerFeedbackRecord]:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            return list_reviewer_feedback(conn, case_id)

    return app


app = create_app(include_archive=True)
