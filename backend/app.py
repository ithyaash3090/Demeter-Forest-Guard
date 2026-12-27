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
    list_cases,
    record_decision,
    seed_default_cases,
)
from .diagnostics import configure_cors, get_live_runtime_diagnostics
from .error_handlers import register_error_handlers
from .exports import build_case_export, render_case_handover_html, safe_export_stem
from .ledger import build_five_case_handover_bundle, record_and_verify_case_ledger
from .models import (
    AlertClusterSummary,
    AlertGroupRequest,
    AlertGroupResponse,
    CaseDetailResponse,
    CaseExportResponse,
    CaseIngestRequest,
    CaseLedgerIntegrityResponse,
    CasesListResponse,
    CleanDbQaReport,
    DecisionAuditHistoryResponse,
    DecisionCreateRequest,
    DecisionRecord,
    FiveCasesReadinessResponse,
    FiveCaseStatusItem,
    FrozenApiContractResponse,
    HandoverManifestBundleResponse,
    RuntimeDiagnosticsResponse,
    SourceAlertRecord,
)
from .pipeline import evaluate_five_case_readiness, ingest_case_payload
from .qa_runner import run_clean_db_route_regression
from .schema_freeze import get_frozen_contract_summary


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
        version="0.1.0",
        description="Forest-cover alert triage, temporal persistence verification, and decision audit API.",
    )
    app.state.db_path = Path(db_path) if db_path is not None else Path("build/demeter.sqlite3")
    app.state.imagery_dir = Path(imagery_dir) if imagery_dir is not None else None
    app.state.seed_on_startup = seed_on_startup
    app.state.include_archive = include_archive
    app.state.db_initialized = False

    configure_cors(app, allowed_origins=allowed_origins)
    register_error_handlers(app)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "demeter-forest-guard"}

    @app.get("/api/meta/contract", response_model=FrozenApiContractResponse)
    def get_api_contract() -> FrozenApiContractResponse:
        return FrozenApiContractResponse(**get_frozen_contract_summary(app))

    @app.get("/api/meta/diagnostics", response_model=RuntimeDiagnosticsResponse)
    def get_runtime_diagnostics() -> RuntimeDiagnosticsResponse:
        db = _ensure_initialized(app)
        return RuntimeDiagnosticsResponse(**get_live_runtime_diagnostics(app, db))

    @app.post("/api/alerts/group", response_model=AlertGroupResponse)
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

    @app.get("/api/cases", response_model=CasesListResponse)
    def get_cases(queue: str | None = Query(default=None)) -> CasesListResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                return list_cases(conn, queue=queue)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/cases/ingest", response_model=CaseDetailResponse, status_code=201)
    def ingest_case(payload: CaseIngestRequest) -> CaseDetailResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                return ingest_case_payload(conn, payload.model_dump(mode="json"))
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/pipeline/five-cases", response_model=FiveCasesReadinessResponse)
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

    @app.get("/api/pipeline/handover-bundle", response_model=HandoverManifestBundleResponse)
    def get_handover_bundle() -> HandoverManifestBundleResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            try:
                return build_five_case_handover_bundle(conn)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/pipeline/qa-report", response_model=CleanDbQaReport)
    def get_clean_db_qa_report(seed_defaults: bool = Query(default=False)) -> CleanDbQaReport:
        return run_clean_db_route_regression(seed_defaults=seed_defaults)

    @app.get("/api/cases/{case_id}/ledger", response_model=CaseLedgerIntegrityResponse)
    def get_case_ledger(case_id: str) -> CaseLedgerIntegrityResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            ledger = record_and_verify_case_ledger(conn, case_id, persist_manifest=True)
        if ledger is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return ledger

    @app.get("/api/cases/{case_id}", response_model=CaseDetailResponse)
    def get_case(case_id: str) -> CaseDetailResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            case = get_case_detail(conn, case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return case

    @app.get("/api/cases/{case_id}/decisions", response_model=DecisionAuditHistoryResponse)
    def get_case_decisions(case_id: str) -> DecisionAuditHistoryResponse:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            history = get_decision_audit_history(conn, case_id)
        if history is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return history

    @app.post("/api/cases/{case_id}/decision", response_model=DecisionRecord, status_code=201)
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

    @app.get("/api/cases/{case_id}/export", response_model=CaseExportResponse)
    def export_case(
        case_id: str,
        format: Literal["json", "html"] = Query(default="json"),
    ) -> Response:
        db = _ensure_initialized(app)
        with get_connection(db) as conn:
            case = get_case_detail(conn, case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

        payload = build_case_export(case)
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

    return app


app = create_app(include_archive=True)
