"""FastAPI application skeleton for Demeter - Forest Guard."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    CaseDetailResponse,
    CaseExportResponse,
    CasesListResponse,
    DecisionCreateRequest,
    DecisionRecord,
)


def create_app(db_path: Path | str | None = None) -> FastAPI:
    """Create and configure the Demeter - Forest Guard FastAPI application."""
    app = FastAPI(
        title="Demeter - Forest Guard API",
        version="0.1.0",
        description="Forest-cover alert triage, temporal persistence verification, and decision audit API.",
    )
    app.state.db_path = Path(db_path) if db_path is not None else Path("build/demeter.sqlite3")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "demeter-forest-guard"}

    @app.get("/api/cases", response_model=CasesListResponse)
    def get_cases(queue: str | None = Query(default=None)) -> CasesListResponse:
        raise HTTPException(
            status_code=501,
            detail=f"Case listing endpoint skeleton ready (queue={queue}); SQLite query lands in P1-T2.",
        )

    @app.get("/api/cases/{case_id}", response_model=CaseDetailResponse)
    def get_case(case_id: str) -> CaseDetailResponse:
        raise HTTPException(
            status_code=501,
            detail=f"Case detail endpoint skeleton ready for {case_id}; SQLite loader lands in P1-T3.",
        )

    @app.post("/api/cases/{case_id}/decision", response_model=DecisionRecord, status_code=201)
    def post_decision(case_id: str, payload: DecisionCreateRequest) -> DecisionRecord:
        raise HTTPException(
            status_code=501,
            detail=f"Decision endpoint skeleton ready for {case_id} ({payload.action}); lands in Phase 3.",
        )

    @app.get("/api/cases/{case_id}/export", response_model=CaseExportResponse)
    def export_case(case_id: str) -> CaseExportResponse:
        raise HTTPException(
            status_code=501,
            detail=f"Export endpoint skeleton ready for {case_id}; lands in Phase 4.",
        )

    return app


app = create_app()
