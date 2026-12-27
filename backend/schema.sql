-- SQLite schema for Demeter - Forest Guard alert triage.
-- Keeps source IDs, alert dates, acquisition dates, and evidence versions distinct.
-- Decisions are append-only so prior reviews and evidence remain recoverable.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    site_id TEXT,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    evidence_version INTEGER NOT NULL DEFAULT 1,
    alert_date TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    queue_state TEXT NOT NULL CHECK (queue_state IN ('ranked', 'needs_clearer_imagery', 'open_review')),
    imagery_state TEXT NOT NULL,
    priority_score REAL,
    priority_max REAL DEFAULT 100.0,
    hectares REAL,
    coverage_ab REAL,
    coverage_followup REAL,
    persistence REAL,
    flagged_pixels INTEGER,
    visible_pixels INTEGER,
    persistent_pixels INTEGER,
    model_score REAL,
    calibrated_confidence REAL,
    protected_area TEXT,
    nearby_fire_count INTEGER NOT NULL DEFAULT 0,
    overlays_json TEXT NOT NULL DEFAULT '{}',
    missing_inputs_json TEXT NOT NULL DEFAULT '[]',
    priority_breakdown_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    source_alert_id TEXT NOT NULL,
    source TEXT NOT NULL,
    alert_date TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    changed_pixels INTEGER,
    ndvi_drop REAL,
    UNIQUE (case_id, source_alert_id)
);

CREATE TABLE IF NOT EXISTS case_frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('A', 'B', 'C')),
    acquired TEXT NOT NULL,
    stac_id TEXT,
    crs TEXT NOT NULL,
    size_json TEXT NOT NULL,
    transform_json TEXT NOT NULL,
    pixel_size_m REAL,
    image_path TEXT NOT NULL,
    valid_path TEXT NOT NULL,
    UNIQUE (case_id, role)
);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    action TEXT NOT NULL CHECK (action IN ('escalate', 'monitor', 'request_imagery', 'dismiss')),
    reviewer TEXT NOT NULL,
    reason TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    evidence_version INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_snapshots (
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    evidence_version INTEGER NOT NULL,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    alert_date TEXT NOT NULL,
    queue_state TEXT NOT NULL,
    priority_score REAL,
    coverage_ab REAL,
    coverage_followup REAL,
    persistence REAL,
    flagged_pixels INTEGER,
    visible_pixels INTEGER,
    persistent_pixels INTEGER,
    captured_at TEXT NOT NULL,
    PRIMARY KEY (case_id, evidence_version)
);

CREATE TRIGGER IF NOT EXISTS prevent_decision_update
BEFORE UPDATE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'decisions table is append-only; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_decision_delete
BEFORE DELETE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'decisions table is append-only; deletes are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_snapshot_update
BEFORE UPDATE ON evidence_snapshots
BEGIN
    SELECT RAISE(ABORT, 'evidence_snapshots table is immutable; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_snapshot_delete
BEFORE DELETE ON evidence_snapshots
BEGIN
    SELECT RAISE(ABORT, 'evidence_snapshots table is immutable; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS handover_manifests (
    manifest_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    evidence_version INTEGER NOT NULL,
    decision_count INTEGER NOT NULL,
    chain_head_sha256 TEXT NOT NULL,
    export_sha256 TEXT NOT NULL,
    benchmark_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, evidence_version, decision_count, chain_head_sha256)
);

CREATE TRIGGER IF NOT EXISTS prevent_manifest_update
BEFORE UPDATE ON handover_manifests
BEGIN
    SELECT RAISE(ABORT, 'handover_manifests table is append-only; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_manifest_delete
BEFORE DELETE ON handover_manifests
BEGIN
    SELECT RAISE(ABORT, 'handover_manifests table is append-only; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS decision_receipts (
    receipt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL UNIQUE REFERENCES decisions(decision_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    evidence_version INTEGER NOT NULL,
    payload_sha256 TEXT NOT NULL,
    previous_chain_sha256 TEXT NOT NULL,
    chain_sha256 TEXT NOT NULL,
    signature_scheme TEXT NOT NULL,
    receipt_hmac_sha256 TEXT,
    issued_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_receipt_update
BEFORE UPDATE ON decision_receipts
BEGIN
    SELECT RAISE(ABORT, 'decision_receipts table is immutable; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_receipt_delete
BEFORE DELETE ON decision_receipts
BEGIN
    SELECT RAISE(ABORT, 'decision_receipts table is immutable; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS sync_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_store TEXT NOT NULL,
    db_sha256 TEXT NOT NULL,
    case_count INTEGER NOT NULL,
    decision_count INTEGER NOT NULL,
    head_chain_sha256 TEXT NOT NULL,
    verified_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_checkpoint_update
BEFORE UPDATE ON sync_checkpoints
BEGIN
    SELECT RAISE(ABORT, 'sync_checkpoints table is append-only; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_checkpoint_delete
BEFORE DELETE ON sync_checkpoints
BEGIN
    SELECT RAISE(ABORT, 'sync_checkpoints table is append-only; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS runtime_boot_audits (
    boot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    contract_version TEXT NOT NULL,
    lock_sha256 TEXT NOT NULL,
    schema_trigger_count INTEGER NOT NULL,
    seeded_case_count INTEGER NOT NULL,
    boot_latency_ms REAL NOT NULL,
    verified_clean INTEGER NOT NULL CHECK (verified_clean IN (0, 1)),
    recorded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_boot_audit_update
BEFORE UPDATE ON runtime_boot_audits
BEGIN
    SELECT RAISE(ABORT, 'runtime_boot_audits table is immutable; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_boot_audit_delete
BEFORE DELETE ON runtime_boot_audits
BEGIN
    SELECT RAISE(ABORT, 'runtime_boot_audits table is immutable; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS rehearsal_resets (
    reset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    db_path TEXT NOT NULL,
    seed_digest_sha256 TEXT NOT NULL,
    case_count INTEGER NOT NULL,
    five_case_ready INTEGER NOT NULL CHECK (five_case_ready IN (0, 1)),
    recorded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_rehearsal_reset_update
BEFORE UPDATE ON rehearsal_resets
BEGIN
    SELECT RAISE(ABORT, 'rehearsal_resets table is immutable; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_rehearsal_reset_delete
BEFORE DELETE ON rehearsal_resets
BEGIN
    SELECT RAISE(ABORT, 'rehearsal_resets table is immutable; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS submission_audits (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_name TEXT NOT NULL,
    problem_id TEXT NOT NULL,
    category TEXT NOT NULL,
    metadata_sha256 TEXT NOT NULL,
    checks_passed INTEGER NOT NULL,
    total_checks INTEGER NOT NULL,
    all_passed INTEGER NOT NULL CHECK (all_passed IN (0, 1)),
    recorded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_submission_audit_update
BEFORE UPDATE ON submission_audits
BEGIN
    SELECT RAISE(ABORT, 'submission_audits table is immutable; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_submission_audit_delete
BEFORE DELETE ON submission_audits
BEGIN
    SELECT RAISE(ABORT, 'submission_audits table is immutable; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS release_signoffs (
    signoff_id INTEGER PRIMARY KEY AUTOINCREMENT,
    release_tag TEXT NOT NULL,
    contract_version TEXT NOT NULL,
    openapi_sha256 TEXT NOT NULL,
    trigger_count INTEGER NOT NULL,
    gates_passed INTEGER NOT NULL,
    total_gates INTEGER NOT NULL,
    signed_off INTEGER NOT NULL CHECK (signed_off IN (0, 1)),
    recorded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_release_signoff_update
BEFORE UPDATE ON release_signoffs
BEGIN
    SELECT RAISE(ABORT, 'release_signoffs table is immutable; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_release_signoff_delete
BEFORE DELETE ON release_signoffs
BEGIN
    SELECT RAISE(ABORT, 'release_signoffs table is immutable; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS external_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    feed_name TEXT NOT NULL,
    external_id TEXT NOT NULL,
    case_id TEXT REFERENCES cases(case_id) ON DELETE CASCADE,
    alert_class TEXT NOT NULL,
    confidence_class TEXT NOT NULL,
    geometry_json TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    provider_permission TEXT NOT NULL,
    revision_no INTEGER NOT NULL DEFAULT 1,
    UNIQUE (feed_name, external_id)
);

CREATE TABLE IF NOT EXISTS external_alert_revisions (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    feed_name TEXT NOT NULL,
    external_id TEXT NOT NULL,
    revision_no INTEGER NOT NULL,
    alert_class TEXT NOT NULL,
    confidence_class TEXT NOT NULL,
    geometry_json TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_external_revision_update
BEFORE UPDATE ON external_alert_revisions
BEGIN
    SELECT RAISE(ABORT, 'external_alert_revisions table is append-only; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_external_revision_delete
BEFORE DELETE ON external_alert_revisions
BEGIN
    SELECT RAISE(ABORT, 'external_alert_revisions table is append-only; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS model_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    evidence_version INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    raw_score REAL NOT NULL,
    calibrated_confidence REAL,
    confidence_available INTEGER NOT NULL DEFAULT 0 CHECK (confidence_available IN (0, 1)),
    provenance_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_model_prediction_update
BEFORE UPDATE ON model_predictions
BEGIN
    SELECT RAISE(ABORT, 'model_predictions table is append-only; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_model_prediction_delete
BEFORE DELETE ON model_predictions
BEGIN
    SELECT RAISE(ABORT, 'model_predictions table is append-only; deletes are not permitted');
END;

CREATE TABLE IF NOT EXISTS refresh_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    feed_name TEXT NOT NULL,
    cursor TEXT NOT NULL,
    last_success_at TEXT,
    status TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviewer_feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    evidence_version INTEGER NOT NULL,
    reviewer TEXT NOT NULL,
    classification TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    not_training_label INTEGER NOT NULL DEFAULT 1 CHECK (not_training_label = 1),
    created_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS prevent_reviewer_feedback_update
BEFORE UPDATE ON reviewer_feedback
BEGIN
    SELECT RAISE(ABORT, 'reviewer_feedback table is append-only; updates are not permitted');
END;

CREATE TRIGGER IF NOT EXISTS prevent_reviewer_feedback_delete
BEFORE DELETE ON reviewer_feedback
BEGIN
    SELECT RAISE(ABORT, 'reviewer_feedback table is append-only; deletes are not permitted');
END;

CREATE INDEX IF NOT EXISTS idx_cases_queue_priority ON cases (queue_state, priority_score DESC);
CREATE INDEX IF NOT EXISTS idx_case_alerts_case_id ON case_alerts (case_id);
CREATE INDEX IF NOT EXISTS idx_case_frames_case_id ON case_frames (case_id);
CREATE INDEX IF NOT EXISTS idx_decisions_case_id ON decisions (case_id, decision_id ASC);
CREATE INDEX IF NOT EXISTS idx_snapshots_case_id ON evidence_snapshots (case_id, evidence_version ASC);
CREATE INDEX IF NOT EXISTS idx_handover_manifests_case_id ON handover_manifests (case_id, manifest_id ASC);
CREATE INDEX IF NOT EXISTS idx_decision_receipts_case_id ON decision_receipts (case_id, receipt_id ASC);
CREATE INDEX IF NOT EXISTS idx_sync_checkpoints_store ON sync_checkpoints (target_store, checkpoint_id DESC);
CREATE INDEX IF NOT EXISTS idx_runtime_boot_audits_ts ON runtime_boot_audits (recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_rehearsal_resets_ts ON rehearsal_resets (recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_submission_audits_ts ON submission_audits (recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_release_signoffs_ts ON release_signoffs (recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_external_alerts_case_id ON external_alerts (case_id, feed_name);
CREATE INDEX IF NOT EXISTS idx_model_predictions_case_id ON model_predictions (case_id, evidence_version);
CREATE INDEX IF NOT EXISTS idx_refresh_jobs_feed ON refresh_jobs (feed_name, job_id DESC);
CREATE INDEX IF NOT EXISTS idx_reviewer_feedback_case ON reviewer_feedback (case_id, feedback_id ASC);
