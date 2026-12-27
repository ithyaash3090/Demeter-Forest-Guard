"""Structured JSON error envelopes and FastAPI exception handlers."""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

STATUS_ERROR_CODES: dict[int, str] = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    500: "INTERNAL_ERROR",
}


def build_error_payload(
    *,
    status_code: int,
    message: str,
    path: str,
    details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a consistent JSON error payload preserving FastAPI's `detail` field."""
    return {
        "status": status_code,
        "error_code": STATUS_ERROR_CODES.get(status_code, f"HTTP_{status_code}"),
        "message": message,
        "detail": message,
        "path": path,
        "errors": details or [],
    }


def _format_validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ())]
        formatted.append(
            {
                "field": ".".join(loc),
                "message": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
        )
    return formatted


def register_error_handlers(app: FastAPI) -> None:
    """Attach structured 400/404/409/422/500 exception handlers to a FastAPI app."""

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = _format_validation_errors(exc)
        summary = errors[0]["message"] if errors else "Request validation failed."
        return JSONResponse(
            status_code=422,
            content=build_error_payload(
                status_code=422,
                message=f"Validation error: {summary}",
                path=request.url.path,
                details=errors,
            ),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        detail_msg = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                status_code=exc.status_code,
                message=detail_msg,
                path=request.url.path,
            ),
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(
        request: Request,
        exc: ValueError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=build_error_payload(
                status_code=400,
                message=str(exc),
                path=request.url.path,
            ),
        )

    @app.exception_handler(sqlite3.IntegrityError)
    async def handle_sqlite_integrity_error(
        request: Request,
        exc: sqlite3.IntegrityError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content=build_error_payload(
                status_code=409,
                message=f"Database integrity error: {exc}",
                path=request.url.path,
            ),
        )
