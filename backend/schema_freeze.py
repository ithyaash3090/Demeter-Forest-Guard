"""Frozen Phase 4 API schema contract and verification helpers."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, get_args

from .models import DecisionAction, FrameRole, ImageryState, QueueState

if TYPE_CHECKING:
    from fastapi import FastAPI

API_CONTRACT_VERSION = "1.0.0"

FROZEN_API_ROUTES: dict[str, tuple[str, ...]] = {
    "/health": ("GET",),
    "/api/meta/contract": ("GET",),
    "/api/meta/diagnostics": ("GET",),
    "/api/alerts/group": ("POST",),
    "/api/cases": ("GET",),
    "/api/cases/ingest": ("POST",),
    "/api/cases/{case_id}": ("GET",),
    "/api/cases/{case_id}/decisions": ("GET",),
    "/api/cases/{case_id}/decision": ("POST",),
    "/api/cases/{case_id}/export": ("GET",),
    "/api/cases/{case_id}/ledger": ("GET",),
    "/api/cases/{case_id}/receipts": ("GET",),
    "/api/pipeline/five-cases": ("GET",),
    "/api/pipeline/handover-bundle": ("GET",),
    "/api/pipeline/qa-report": ("GET",),
    "/api/pipeline/stress-report": ("GET",),
    "/api/pipeline/checkpoints": ("GET", "POST"),
    "/api/pipeline/startup-audit": ("GET",),
    "/api/pipeline/rehearsal-readiness": ("GET",),
    "/api/pipeline/submission-audit": ("GET",),
    "/api/pipeline/release-signoff": ("GET",),
}

FROZEN_REQUIRED_MODELS: tuple[str, ...] = (
    "AlertClusterSummary",
    "AlertGroupRequest",
    "AlertGroupResponse",
    "CaseDetailResponse",
    "CaseExportResponse",
    "CaseIngestRequest",
    "CaseLedgerIntegrityResponse",
    "CaseReceiptAuditResponse",
    "CasesListResponse",
    "CaseSummary",
    "CleanDbQaReport",
    "ClusteringStressMetrics",
    "CoverageBreakdown",
    "DateTimelineSummary",
    "DecisionAuditHistoryResponse",
    "DecisionChainLink",
    "DecisionCreateRequest",
    "DecisionRecord",
    "DependencySpecStatus",
    "EvidenceSnapshotRecord",
    "FinalReleaseSignoffReport",
    "FiveCaseManifestEntry",
    "FiveCasesReadinessResponse",
    "FrameRecord",
    "FrozenApiContractResponse",
    "GridSpec",
    "HandoverManifestBundleResponse",
    "ImageryMetrics",
    "PriorityBreakdownItem",
    "RankingStressReport",
    "RehearsalCaseCheck",
    "RehearsalStabilityReport",
    "ReleaseGateCheck",
    "RouteRegressionCheck",
    "RuntimeDiagnosticsResponse",
    "SignedDecisionReceipt",
    "SourceAlertRecord",
    "StartupPreflightReport",
    "SubmissionAuditReport",
    "SubmissionCheckItem",
    "SyncCheckpointListResponse",
    "SyncCheckpointRecord",
    "SyncCheckpointRequest",
)


def compute_openapi_digest(app: FastAPI) -> str:
    """Return deterministic SHA-256 hex digest of the frozen FastAPI OpenAPI document."""
    schema = app.openapi()
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_frozen_contract_summary(app: FastAPI) -> dict:
    """Return frozen contract metadata, routes, enums, and OpenAPI schema digest."""
    return {
        "contract_version": API_CONTRACT_VERSION,
        "openapi_sha256": compute_openapi_digest(app),
        "routes": {path: list(methods) for path, methods in FROZEN_API_ROUTES.items()},
        "queue_states": list(get_args(QueueState)),
        "imagery_states": list(get_args(ImageryState)),
        "decision_actions": list(get_args(DecisionAction)),
        "frame_roles": list(get_args(FrameRole)),
    }


def verify_frozen_api_contract(app: FastAPI) -> dict[str, str]:
    """Assert that every frozen route, HTTP method, and OpenAPI model schema exists."""
    spec = app.openapi()
    paths = spec.get("paths", {})
    schemas = spec.get("components", {}).get("schemas", {})

    for path, methods in FROZEN_API_ROUTES.items():
        if path not in paths:
            raise AssertionError(f"Frozen API route missing from OpenAPI spec: {path}")
        available_methods = {m.upper() for m in paths[path]}
        for method in methods:
            if method.upper() not in available_methods:
                raise AssertionError(
                    f"Frozen HTTP method {method} missing for route {path}; got {sorted(available_methods)}"
                )

    missing_models = [name for name in FROZEN_REQUIRED_MODELS if name not in schemas]
    if missing_models:
        raise AssertionError(f"Frozen OpenAPI schemas missing: {missing_models}")

    return {
        "contract_version": API_CONTRACT_VERSION,
        "openapi_sha256": compute_openapi_digest(app),
    }
