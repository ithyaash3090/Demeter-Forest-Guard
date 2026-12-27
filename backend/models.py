"""Pydantic JSON contracts for cases, imagery handoffs, priority, and decisions."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

QueueState = Literal["ranked", "needs_clearer_imagery", "open_review"]
ImageryState = Literal["eligible", "needs_clearer_imagery", "open_review"]
FrameRole = Literal["A", "B", "C"]
DecisionAction = Literal["escalate", "monitor", "request_imagery", "dismiss"]


class GridSpec(BaseModel):
    """Shared raster grid metadata matching imagery/README.md."""

    crs: str = Field(min_length=1)
    size: list[int] = Field(min_length=2, max_length=2)
    transform: list[float] = Field(min_length=6, max_length=6)
    pixel_size_m: float | None = None

    @field_validator("size")
    @classmethod
    def validate_positive_dimensions(cls, value: list[int]) -> list[int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("Grid dimensions must be positive")
        return value

    @field_validator("transform")
    @classmethod
    def validate_finite_transform(cls, value: list[float]) -> list[float]:
        if not all(math.isfinite(item) for item in value):
            raise ValueError("Grid transform values must be finite numbers")
        return value

    @field_validator("pixel_size_m")
    @classmethod
    def validate_finite_pixel_size(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("pixel_size_m must be a positive finite number")
        return value


class FrameRecord(BaseModel):
    """Single dated observation frame (baseline A, change B, or follow-up C)."""

    role: FrameRole
    acquired: date
    stac_id: str | None = None
    grid: GridSpec
    image: str = Field(min_length=1)
    valid: str = Field(min_length=1)


class OverlaySet(BaseModel):
    """Relative asset paths for change outline and binary change overlays."""

    outline: str | None = None
    change: str | None = None
    heatmap: str | None = None


class ImageryMetrics(BaseModel):
    """Raw pixel counts and unrounded coverage/persistence ratios."""

    coverage_ab: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage_followup: float | None = Field(default=None, ge=0.0, le=1.0)
    persistence: float | None = Field(default=None, ge=0.0, le=1.0)
    flagged: int | None = Field(default=None, ge=0)
    visible: int | None = Field(default=None, ge=0)
    persistent: int | None = Field(default=None, ge=0)
    state: ImageryState


class SourceAlertRecord(BaseModel):
    """Individual alert report grouped into a review case."""

    source_alert_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    alert_date: date
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    changed_pixels: int | None = Field(default=None, ge=0)
    ndvi_drop: float | None = None

    @field_validator("source_alert_id", "source")
    @classmethod
    def reject_blank_alert_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Alert identifier and source must not be blank")
        return cleaned


class PriorityBreakdownItem(BaseModel):
    """Explainable factor contribution toward investigation priority."""

    factor: str = Field(min_length=1)
    awarded: float | None = None
    max_points: float = Field(gt=0)
    available: bool = True
    detail: str = ""


class DecisionRecord(BaseModel):
    """Persisted reviewer decision entry preserving original evidence metadata."""

    decision_id: int
    case_id: str
    action: DecisionAction
    reviewer: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    notes: str = ""
    evidence_version: int = Field(ge=1)
    created_at: str = Field(min_length=1)


class DecisionCreateRequest(BaseModel):
    """Request payload for POST /api/cases/{case_id}/decision."""

    action: DecisionAction
    reviewer: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    notes: str = ""
    expected_version: int | None = Field(default=None, ge=1)
    expected_last_decision_id: int | None = Field(default=None, ge=0)

    @field_validator("reviewer", "reason")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned

    @field_validator("notes")
    @classmethod
    def normalize_notes(cls, value: str) -> str:
        return value.replace("\r\n", "\n").replace("\r", "\n").strip()


class EvidenceSnapshotRecord(BaseModel):
    """Immutable evidence state captured for an evidence_version."""

    case_id: str
    evidence_version: int = Field(ge=1)
    source: str
    source_id: str
    alert_date: date
    queue_state: QueueState
    priority_score: float | None = None
    coverage_ab: float | None = None
    coverage_followup: float | None = None
    persistence: float | None = None
    flagged_pixels: int | None = None
    visible_pixels: int | None = None
    persistent_pixels: int | None = None
    captured_at: str


class DecisionAuditHistoryResponse(BaseModel):
    """Full append-only decision history and captured evidence revisions for a case."""

    case_id: str
    current_evidence_version: int = Field(ge=1)
    decision_count: int = Field(ge=0)
    decisions: list[DecisionRecord]
    evidence_snapshots: list[EvidenceSnapshotRecord]


class CaseSummary(BaseModel):
    """Queue item summary returned by GET /api/cases."""

    case_id: str = Field(min_length=1)
    site_id: str | None = None
    title: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    alert_date: date
    latitude: float | None = None
    longitude: float | None = None
    queue_state: QueueState
    priority_score: float | None = None
    priority_max: float = 100.0
    raw_priority_points: float | None = None
    available_priority_max: float = 100.0
    hectares: float | None = None
    metrics: ImageryMetrics
    model_score: float | None = None
    calibrated_confidence: float | None = None
    confidence_available: bool = False
    confidence_note: str | None = None
    protected_area: str | None = None
    nearby_fire_count: int = 0
    alert_count: int = 1
    distinct_alert_dates: int = 1
    latest_decision: DecisionRecord | None = None


class DateTimelineSummary(BaseModel):
    """Explicit separation between report alert dates and image acquisition dates."""

    alert_dates: list[date]
    distinct_alert_date_count: int
    first_alert_date: date
    last_alert_date: date
    acquisition_dates: dict[FrameRole, date]
    baseline_to_alert_days: int | None = None
    alert_to_followup_days: int | None = None


class CoverageBreakdown(BaseModel):
    """Explainable coverage, persistence, and <70% threshold breakdown."""

    coverage_ab_pct: float | None = None
    coverage_followup_pct: float | None = None
    persistence_pct: float | None = None
    threshold_pct: float = 70.0
    passes_ab_gate: bool
    passes_followup_gate: bool
    hold_reasons: list[str] = Field(default_factory=list)
    explanation: str


class CasesListResponse(BaseModel):
    """Top-level response for GET /api/cases."""

    ranked: list[CaseSummary]
    needs_clearer_imagery: list[CaseSummary]
    open_review: list[CaseSummary]
    total_cases: int


class CaseDetailResponse(CaseSummary):
    """Full inspection response for GET /api/cases/{case_id}."""

    frames: list[FrameRecord]
    overlays: OverlaySet = Field(default_factory=OverlaySet)
    alerts: list[SourceAlertRecord] = Field(default_factory=list)
    decisions: list[DecisionRecord] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    priority_breakdown: list[PriorityBreakdownItem] = Field(default_factory=list)
    dates_summary: DateTimelineSummary | None = None
    coverage_breakdown: CoverageBreakdown | None = None

    @model_validator(mode="after")
    def validate_chronological_frames(self) -> CaseDetailResponse:
        if not self.frames:
            return self
        roles = [frame.role for frame in self.frames]
        expected_prefix = ["A", "B", "C"][: len(roles)]
        if roles != expected_prefix:
            raise ValueError(f"Frames must follow A, B, C order; got {roles}")
        for prev, curr in zip(self.frames, self.frames[1:]):
            if not prev.acquired < curr.acquired:
                raise ValueError("Frame acquisition dates must strictly increase (A < B < C)")
        return self


class BenchmarkResult(BaseModel):
    """Pixel metrics for one detector on the held-out benchmark."""

    model_name: str
    model_version: str
    evaluation_split: Literal["test"]
    score_type: Literal["calibrated_probability", "raw_change_score"]
    decision_threshold: float = Field(ge=0, le=1)
    threshold_selected_on: Literal["validation_only"]
    calibration_method: str
    iou: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    false_positive_rate: float = Field(ge=0, le=1)
    provenance_id: str
    checkpoint_sha256: str | None


class ExportBenchmark(BaseModel):
    """Reference results independent of case evidence and scoring."""

    dataset_id: str
    dataset_revision: str
    split_counts: dict[Literal["train", "val", "test"], int]
    linked_groups: int
    scope_limitation: str
    limitations: list[str]
    models: list[BenchmarkResult]


class CaseExportResponse(BaseModel):
    """Structured JSON handover returned by GET /api/cases/{case_id}/export."""

    exported_at: str
    case: CaseDetailResponse
    decision_history: list[DecisionRecord]
    model_version: str | None = None
    uncertainty_summary: str | None = None
    exclusions: list[str] = Field(default_factory=list)
    reviewer_feedback: list[ReviewerFeedbackRecord] = Field(default_factory=list)
    benchmark: ExportBenchmark | None = None
    disclaimer: str = (
        "Satellite observations and model/RGB scores support human triage only; "
        "field verification or external evidence is required for legal conclusions."
    )


class AlertPointInput(BaseModel):
    """Input alert point for spatial-temporal DBSCAN grouping."""

    source_alert_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    alert_date: date
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    changed_pixels: int | None = Field(default=None, ge=0)
    ndvi_drop: float | None = None
    site_id: str | None = None

    @field_validator("source_alert_id", "source")
    @classmethod
    def reject_blank_point_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Alert identifier and source must not be blank")
        return cleaned


class AlertGroupRequest(BaseModel):
    """Request payload for POST /api/alerts/group."""

    alerts: list[AlertPointInput]
    radius_m: float = Field(default=500.0, gt=0.0)
    window_days: int = Field(default=14, ge=0)


class AlertClusterSummary(BaseModel):
    """Grouped alert cluster or isolated singleton output."""

    cluster_id: str
    alerts: list[SourceAlertRecord]
    distinct_dates: list[date]
    distinct_date_count: int
    center_lat: float
    center_lon: float
    first_alert_date: date
    last_alert_date: date
    is_singleton: bool


class AlertGroupResponse(BaseModel):
    """Response payload for POST /api/alerts/group."""

    clusters: list[AlertClusterSummary]
    total_alerts: int
    cluster_count: int
    singleton_count: int


class CaseIngestRequest(BaseModel):
    """Request payload for POST /api/cases/ingest to wire a complete case."""

    case_id: str = Field(min_length=1)
    site_id: str | None = None
    title: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    alert_date: date
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    hectares: float | None = Field(default=None, ge=0.0)
    model_score: float | None = Field(default=None, ge=0.0, le=1.0)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_available: bool = False
    confidence_note: str | None = None
    protected_area: str | None = None
    protected_area_overlap: bool | None = None
    nearby_fire_count: int = Field(default=0, ge=0)
    overlays: OverlaySet = Field(default_factory=OverlaySet)
    metrics: ImageryMetrics
    frames: list[FrameRecord] = Field(default_factory=list)
    alerts: list[SourceAlertRecord] = Field(default_factory=list)

    @field_validator("case_id", "title", "source", "source_id")
    @classmethod
    def reject_blank_ingest_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Case fields must not be blank")
        return cleaned

    @field_validator("case_id")
    @classmethod
    def validate_safe_case_id(cls, value: str) -> str:
        if ".." in value or not SAFE_CASE_ID_RE.fullmatch(value):
            raise ValueError(
                "case_id must be 1-128 characters of [A-Za-z0-9._-] without '..'"
            )
        return value

    @field_validator("latitude", "longitude", "hectares", "model_score", "calibrated_confidence")
    @classmethod
    def validate_finite_optional_floats(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Numeric case fields must be finite")
        return value


class FiveCaseStatusItem(BaseModel):
    """Readiness report row for GET /api/pipeline/five-cases."""

    case_id: str
    expected_queue: QueueState
    actual_queue: QueueState
    queue_matches: bool
    frame_count: int
    alert_count: int
    distinct_alert_dates: int
    priority_score: float | None = None
    confidence_available: bool
    export_ready: bool


class FiveCasesReadinessResponse(BaseModel):
    """Aggregate five-case wiring readiness payload."""

    ready: bool
    cases: list[FiveCaseStatusItem]


class FrozenApiContractResponse(BaseModel):
    """Frozen API contract metadata and OpenAPI digest returned by GET /api/meta/contract."""

    contract_version: str
    openapi_sha256: str
    routes: dict[str, list[str]]
    queue_states: list[str]
    imagery_states: list[str]
    decision_actions: list[str]
    frame_roles: list[str]


class RuntimeDiagnosticsResponse(BaseModel):
    """CPU runtime and CORS diagnostics returned by GET /api/meta/diagnostics."""

    status: str
    python_version: str
    platform_system: str
    cpu_count: int
    allowed_origins: list[str]
    db_size_bytes: int
    total_cases: int
    queue_counts: dict[str, int]


class DecisionChainLink(BaseModel):
    """Cryptographic hash link over a single append-only reviewer decision."""

    decision_id: int = Field(ge=1)
    action: DecisionAction
    reviewer: str
    reason: str
    evidence_version: int = Field(ge=1)
    created_at: str
    previous_sha256: str
    entry_sha256: str


class CaseLedgerIntegrityResponse(BaseModel):
    """Tamper-evident audit ledger state for one case returned by GET /api/cases/{id}/ledger."""

    case_id: str
    evidence_version: int = Field(ge=1)
    snapshot_verified: bool
    append_only_triggers: list[str]
    triggers_verified: bool
    decision_count: int = Field(ge=0)
    chain_head_sha256: str
    export_sha256: str
    benchmark_sha256: str
    sites_index_aligned: bool
    links: list[DecisionChainLink]
    manifest_recorded_at: str | None = None


class FiveCaseManifestEntry(BaseModel):
    """Per-case digest entry in a verified five-case handover bundle."""

    case_id: str
    queue_state: QueueState
    decision_count: int = Field(ge=0)
    chain_head_sha256: str
    json_sha256: str
    html_sha256: str
    verified: bool


class HandoverManifestBundleResponse(BaseModel):
    """Reproducible five-case handover bundle returned by GET /api/pipeline/handover-bundle."""

    contract_version: str
    generated_at: str
    benchmark_sha256: str
    all_verified: bool
    cases: list[FiveCaseManifestEntry]


class RouteRegressionCheck(BaseModel):
    """Single API route verification result from clean-DB independent regression QA."""

    route: str
    method: str
    status_code: int
    passed: bool
    detail: str


class CleanDbQaReport(BaseModel):
    """Aggregate clean-DB route coverage report returned by GET /api/pipeline/qa-report."""

    contract_version: str
    seed_defaults: bool
    total_routes: int = Field(ge=0)
    covered_routes: int = Field(ge=0)
    route_coverage_pct: float = Field(ge=0.0, le=100.0)
    passed_checks: int = Field(ge=0)
    failed_checks: int = Field(ge=0)
    all_passed: bool
    checks: list[RouteRegressionCheck]


class ClusteringStressMetrics(BaseModel):
    """Permutation-invariance and same-date flood metrics from DBSCAN stress testing."""

    alert_count: int = Field(ge=0)
    cluster_count: int = Field(ge=0)
    singleton_count: int = Field(ge=0)
    duplicate_flood_isolated: bool
    permutation_invariant: bool
    duration_ms: float = Field(ge=0.0)


class RankingStressReport(BaseModel):
    """Extended-site queue and ranking stability report returned by GET /api/pipeline/stress-report."""

    five_cases_passed_first: bool
    extra_sites_ingested: int = Field(ge=0)
    total_cases_after_expansion: int = Field(ge=0)
    ranked_order_deterministic: bool
    primary_five_preserved: bool
    queue_counts: dict[str, int]
    clustering: ClusteringStressMetrics
    duration_ms: float = Field(ge=0.0)
    all_passed: bool


class SignedDecisionReceipt(BaseModel):
    """Immutable per-decision cryptographic receipt written on decision commit."""

    receipt_id: int = Field(ge=1)
    decision_id: int = Field(ge=1)
    case_id: str
    evidence_version: int = Field(ge=1)
    payload_sha256: str
    previous_chain_sha256: str
    chain_sha256: str
    signature_scheme: Literal["sha256-chain", "hmac-sha256"]
    receipt_hmac_sha256: str | None = None
    issued_at: str


class CaseReceiptAuditResponse(BaseModel):
    """Verification report across every decision receipt and immutability trigger for a case."""

    case_id: str
    decision_count: int = Field(ge=0)
    receipt_count: int = Field(ge=0)
    missing_receipt_ids: list[int] = Field(default_factory=list)
    tampered_receipt_ids: list[int] = Field(default_factory=list)
    receipt_triggers_verified: bool
    chain_head_sha256: str
    hmac_verified: bool | None = None
    all_verified: bool
    receipts: list[SignedDecisionReceipt] = Field(default_factory=list)


class SyncCheckpointRequest(BaseModel):
    """Request payload for POST /api/pipeline/checkpoints."""

    target_store: str = Field(min_length=1)
    verified_by: str = Field(min_length=1)

    @field_validator("target_store", "verified_by")
    @classmethod
    def reject_blank_checkpoint_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Checkpoint fields must not be blank")
        return cleaned


class SyncCheckpointRecord(BaseModel):
    """Immutable replication checkpoint watermark recorded in SQLite."""

    checkpoint_id: int = Field(ge=1)
    target_store: str
    db_sha256: str
    case_count: int = Field(ge=0)
    decision_count: int = Field(ge=0)
    head_chain_sha256: str
    verified_by: str
    created_at: str


class SyncCheckpointListResponse(BaseModel):
    """Recorded sync checkpoints returned by GET /api/pipeline/checkpoints."""

    total_checkpoints: int = Field(ge=0)
    checkpoints: list[SyncCheckpointRecord] = Field(default_factory=list)


class DependencySpecStatus(BaseModel):
    """Version check result for a single locked backend package requirement."""

    package: str
    requirement_spec: str
    locked_version: str
    installed_version: str | None = None
    within_bounds: bool


class StartupPreflightReport(BaseModel):
    """Reproducible backend dependency, startup, and hygiene verification report."""

    contract_version: str
    python_version: str
    requirements_sha256: str
    lock_sha256: str
    dependencies_locked: bool
    dependencies_within_bounds: bool
    cold_boot_ms: float = Field(ge=0.0)
    seeded_case_count: int = Field(ge=0)
    schema_triggers_verified: bool
    backend_ast_clean: bool
    dependencies: list[DependencySpecStatus] = Field(default_factory=list)
    hygiene_warnings: list[str] = Field(default_factory=list)
    all_passed: bool


class RehearsalCaseCheck(BaseModel):
    """Verification outcome for one walkthrough case during demo rehearsal probing."""

    case_id: str
    queue_state: QueueState
    frame_count: int = Field(ge=0)
    alert_count: int = Field(ge=0)
    export_status_code: int
    passed: bool


class RehearsalStabilityReport(BaseModel):
    """Deterministic demo DB reset and live stability report returned by GET /api/pipeline/rehearsal-readiness."""

    contract_version: str
    seed_digest_sha256: str
    deterministic_reset_verified: bool
    reset_after_rehearsal_clean: bool
    total_seeded_cases: int = Field(ge=0)
    rehearsal_requests_sent: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    max_latency_ms: float = Field(ge=0.0)
    walkthrough_cases: list[RehearsalCaseCheck] = Field(default_factory=list)
    all_passed: bool


class SubmissionCheckItem(BaseModel):
    """Individual metadata, link, deployment, or attribution audit verification."""

    check_id: str
    category: str
    passed: bool
    detail: str


class SubmissionAuditReport(BaseModel):
    """Project submission compliance report returned by GET /api/pipeline/submission-audit."""

    team_name: str
    problem_id: str
    category: str
    team_lead: str
    repo_url: str
    metadata_sha256: str
    total_checks: int = Field(ge=0)
    passed_checks: int = Field(ge=0)
    failed_checks: int = Field(ge=0)
    relative_links_checked: int = Field(ge=0)
    broken_links: list[str] = Field(default_factory=list)
    checks: list[SubmissionCheckItem] = Field(default_factory=list)
    all_passed: bool


class ReleaseGateCheck(BaseModel):
    """Single cross-phase backend verification gate in the final release sign-off."""

    gate_id: str
    phase: str
    passed: bool
    detail: str


class FinalReleaseSignoffReport(BaseModel):
    """Final release readiness & 28-task sign-off report returned by GET /api/pipeline/release-signoff."""

    release_tag: str
    contract_version: str
    openapi_sha256: str
    phases_completed_for_lead: int = Field(ge=0, le=7)
    planned_tasks_per_member: int = Field(ge=0)
    trigger_count: int = Field(ge=0)
    total_gates: int = Field(ge=0)
    passed_gates: int = Field(ge=0)
    failed_gates: int = Field(ge=0)
    all_signed_off: bool
    gates: list[ReleaseGateCheck] = Field(default_factory=list)


class CasePredictionCreateRequest(BaseModel):
    """Separate model prediction submission decoupled from imagery observations."""

    evidence_version: int = Field(ge=1)
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    raw_score: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_available: bool = False
    provenance_id: str = Field(min_length=1)


class CasePredictionRecord(CasePredictionCreateRequest):
    """Stored append-only prediction tied to a specific case evidence version."""

    prediction_id: int
    case_id: str
    recorded_at: str


class ExternalAlertImportRequest(BaseModel):
    """Normalized import request for INPE DETER, GLAD, or RADD external feeds."""

    feed_name: Literal["INPE_DETER", "GLAD", "RADD"]
    case_id: str | None = None
    api_key: str | None = None
    records: list[dict] = Field(default_factory=list)


class ExternalAlertImportResponse(BaseModel):
    """Idempotent external alert reconciliation outcome."""

    feed_name: str
    status: str
    inserted: int = Field(ge=0)
    revised: int = Field(ge=0)
    unchanged: int = Field(ge=0)
    total_processed: int = Field(ge=0)
    provider_permission: str
    error: str | None = None


class ReviewerFeedbackRequest(BaseModel):
    """Human impression/correction kept strictly separate from ML training labels."""

    reviewer: str = Field(min_length=1)
    classification: Literal[
        "confirmed_forest_loss",
        "seasonal_crops",
        "burn_or_fire",
        "regrowth",
        "cloud_or_shadow_artifact",
        "uncertain",
    ]
    notes: str = ""
    evidence_version: int | None = Field(default=None, ge=1)


class ReviewerFeedbackRecord(BaseModel):
    """Persisted reviewer correction entry marked not_training_label=True."""

    feedback_id: int
    case_id: str
    evidence_version: int
    reviewer: str
    classification: str
    notes: str
    not_training_label: bool = True
    created_at: str
