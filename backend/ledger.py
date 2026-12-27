"""Tamper-evident audit hash chains, SQLite trigger checks, and handover manifests."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from .db import get_case_detail, utc_now_iso
from .exports import (
    _REFERENCE,
    build_case_export,
    render_case_handover_html,
    safe_export_stem,
)
from .models import (
    CaseDetailResponse,
    CaseLedgerIntegrityResponse,
    DecisionChainLink,
    DecisionRecord,
    FiveCaseManifestEntry,
    HandoverManifestBundleResponse,
)
from .pipeline import FIVE_CASE_EXPECTED_QUEUES, SITES_INDEX_PATH
from .schema_freeze import API_CONTRACT_VERSION

GENESIS_CHAIN_HASH = "0" * 64
REQUIRED_APPEND_ONLY_TRIGGERS: tuple[str, ...] = (
    "prevent_decision_update",
    "prevent_decision_delete",
    "prevent_snapshot_update",
    "prevent_snapshot_delete",
    "prevent_manifest_update",
    "prevent_manifest_delete",
)
FRONTEND_DIST_DIR = Path(__file__).resolve().parents[1] / "frontend" / "dist"


def compute_canonical_sha256(payload: object) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON data."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_sqlite_immutability_triggers(conn: sqlite3.Connection) -> tuple[list[str], bool]:
    """Return active SQLite immutability triggers and whether all required guards exist."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name ASC"
    ).fetchall()
    present = {str(row[0]) for row in rows}
    required_set = set(REQUIRED_APPEND_ONLY_TRIGGERS)
    matched = sorted(present & required_set)
    return matched, required_set.issubset(present)


def build_decision_hash_chain(
    decisions: Sequence[DecisionRecord],
) -> tuple[str, list[DecisionChainLink]]:
    """Build a sequential SHA-256 audit chain across ordered decision records."""
    links: list[DecisionChainLink] = []
    previous = GENESIS_CHAIN_HASH
    for record in sorted(decisions, key=lambda item: item.decision_id):
        link_payload = {
            "previous_sha256": previous,
            "decision_id": record.decision_id,
            "case_id": record.case_id,
            "action": record.action,
            "reviewer": record.reviewer,
            "reason": record.reason,
            "notes": record.notes,
            "evidence_version": record.evidence_version,
            "created_at": record.created_at,
        }
        entry_hash = compute_canonical_sha256(link_payload)
        links.append(
            DecisionChainLink(
                decision_id=record.decision_id,
                action=record.action,
                reviewer=record.reviewer,
                reason=record.reason,
                evidence_version=record.evidence_version,
                created_at=record.created_at,
                previous_sha256=previous,
                entry_sha256=entry_hash,
            )
        )
        previous = entry_hash
    return previous, links


def verify_decision_hash_chain(
    decisions: Sequence[DecisionRecord],
    links: Sequence[DecisionChainLink],
    expected_head_sha256: str,
) -> bool:
    """Verify recorded chain links match canonical SHA-256 hashes and expected head."""
    computed_head, expected_links = build_decision_hash_chain(decisions)
    if computed_head != expected_head_sha256:
        return False
    return list(links) == expected_links


def verify_snapshot_alignment(conn: sqlite3.Connection, case: CaseDetailResponse) -> bool:
    """Verify immutable evidence_snapshots row matches current case evidence metrics."""
    row = conn.execute(
        """
        SELECT source, source_id, alert_date, queue_state,
               coverage_ab, coverage_followup, persistence,
               flagged_pixels, visible_pixels, persistent_pixels
        FROM evidence_snapshots
        WHERE case_id = ? AND evidence_version = ?
        """,
        (case.case_id, case.version),
    ).fetchone()
    if row is None:
        return False

    metrics = case.metrics
    return (
        row["source"] == case.source
        and row["source_id"] == case.source_id
        and row["alert_date"] == case.alert_date.isoformat()
        and row["queue_state"] == case.queue_state
        and row["coverage_ab"] == metrics.coverage_ab
        and row["coverage_followup"] == metrics.coverage_followup
        and row["persistence"] == metrics.persistence
        and row["flagged_pixels"] == metrics.flagged
        and row["visible_pixels"] == metrics.visible
        and row["persistent_pixels"] == metrics.persistent
    )


def compute_benchmark_sha256() -> str:
    """Compute canonical SHA-256 digest of the packaged Forest-Change benchmark."""
    return compute_canonical_sha256(_REFERENCE.model_dump(mode="json"))


def is_site_index_aligned(case: CaseDetailResponse, sites_path: Path = SITES_INDEX_PATH) -> bool:
    """Confirm acquisition metadata in frontend/src/sites.json aligns with case frames."""
    if not sites_path.is_file():
        return False
    payload = json.loads(sites_path.read_text(encoding="utf-8"))
    sites = {item.get("case_id"): item for item in payload.get("sites", [])}
    entry = sites.get(case.case_id)
    if entry is None:
        return True
    expected_dates = {
        frame["role"]: frame["acquired"]
        for frame in entry.get("frames", [])
        if "role" in frame and "acquired" in frame
    }
    actual_dates = {frame.role: frame.acquired.isoformat() for frame in case.frames}
    return expected_dates == actual_dates


def _persist_manifest_if_new(
    conn: sqlite3.Connection,
    *,
    case_id: str,
    evidence_version: int,
    decision_count: int,
    chain_head_sha256: str,
    export_sha256: str,
    benchmark_sha256: str,
) -> str:
    existing = conn.execute(
        """
        SELECT created_at
        FROM handover_manifests
        WHERE case_id = ?
          AND evidence_version = ?
          AND decision_count = ?
          AND chain_head_sha256 = ?
        """,
        (case_id, evidence_version, decision_count, chain_head_sha256),
    ).fetchone()
    if existing is not None:
        return str(existing["created_at"])

    recorded_at = utc_now_iso()
    conn.execute(
        """
        INSERT INTO handover_manifests (
            case_id, evidence_version, decision_count, chain_head_sha256,
            export_sha256, benchmark_sha256, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            case_id,
            evidence_version,
            decision_count,
            chain_head_sha256,
            export_sha256,
            benchmark_sha256,
            recorded_at,
        ),
    )
    return recorded_at


def record_and_verify_case_ledger(
    conn: sqlite3.Connection,
    case_id: str,
    *,
    persist_manifest: bool = True,
) -> CaseLedgerIntegrityResponse | None:
    """Compute and optionally record tamper-evident ledger metadata for one case."""
    case = get_case_detail(conn, case_id)
    if case is None:
        return None

    triggers, triggers_ok = verify_sqlite_immutability_triggers(conn)
    snapshot_ok = verify_snapshot_alignment(conn, case)
    chain_head, links = build_decision_hash_chain(case.decisions)
    export_payload = build_case_export(case)
    export_sha256 = compute_canonical_sha256(export_payload.model_dump(mode="json"))
    benchmark_sha256 = compute_benchmark_sha256()
    sites_ok = is_site_index_aligned(case)

    recorded_at: str | None = None
    if persist_manifest:
        recorded_at = _persist_manifest_if_new(
            conn,
            case_id=case.case_id,
            evidence_version=case.version,
            decision_count=len(case.decisions),
            chain_head_sha256=chain_head,
            export_sha256=export_sha256,
            benchmark_sha256=benchmark_sha256,
        )

    return CaseLedgerIntegrityResponse(
        case_id=case.case_id,
        evidence_version=case.version,
        snapshot_verified=snapshot_ok,
        append_only_triggers=triggers,
        triggers_verified=triggers_ok,
        decision_count=len(case.decisions),
        chain_head_sha256=chain_head,
        export_sha256=export_sha256,
        benchmark_sha256=benchmark_sha256,
        sites_index_aligned=sites_ok,
        links=links,
        manifest_recorded_at=recorded_at,
    )


def _validate_safe_output_dir(output_dir: Path | str, dist_dir: Path = FRONTEND_DIST_DIR) -> Path:
    resolved_out = Path(output_dir).resolve()
    resolved_dist = dist_dir.resolve()
    if resolved_out == resolved_dist or resolved_dist in resolved_out.parents:
        raise ValueError("Handover bundle output directory cannot live inside frontend/dist")
    resolved_out.mkdir(parents=True, exist_ok=True)
    return resolved_out


def build_five_case_handover_bundle(
    conn: sqlite3.Connection,
    output_dir: Path | str | None = None,
) -> HandoverManifestBundleResponse:
    """Verify and optionally materialize a reproducible 5-case handover bundle."""
    target_dir = _validate_safe_output_dir(output_dir) if output_dir is not None else None
    benchmark_sha256 = compute_benchmark_sha256()
    entries: list[FiveCaseManifestEntry] = []

    for case_id in FIVE_CASE_EXPECTED_QUEUES:
        case = get_case_detail(conn, case_id)
        if case is None:
            raise ValueError(f"Missing required demo case '{case_id}' for handover bundle")

        ledger = record_and_verify_case_ledger(conn, case_id, persist_manifest=False)
        if ledger is None:
            raise ValueError(f"Unable to construct ledger for case '{case_id}'")

        export_payload = build_case_export(case)
        json_bytes = export_payload.model_dump_json(indent=2).encode("utf-8")
        html_text = render_case_handover_html(export_payload)
        html_bytes = html_text.encode("utf-8")
        json_sha256 = hashlib.sha256(json_bytes).hexdigest()
        html_sha256 = hashlib.sha256(html_bytes).hexdigest()

        verified = (
            ledger.snapshot_verified
            and ledger.triggers_verified
            and ledger.sites_index_aligned
            and export_payload.decision_history == case.decisions
            and all(dec.reason in html_text for dec in case.decisions)
        )
        entries.append(
            FiveCaseManifestEntry(
                case_id=case.case_id,
                queue_state=case.queue_state,
                decision_count=ledger.decision_count,
                chain_head_sha256=ledger.chain_head_sha256,
                json_sha256=json_sha256,
                html_sha256=html_sha256,
                verified=verified,
            )
        )

        if target_dir is not None:
            stem = safe_export_stem(case.case_id)
            (target_dir / f"{stem}.json").write_bytes(json_bytes)
            (target_dir / f"{stem}.html").write_bytes(html_bytes)

    bundle = HandoverManifestBundleResponse(
        contract_version=API_CONTRACT_VERSION,
        generated_at=utc_now_iso(),
        benchmark_sha256=benchmark_sha256,
        all_verified=bool(entries) and all(entry.verified for entry in entries),
        cases=entries,
    )
    if target_dir is not None:
        (target_dir / "manifest.json").write_bytes(bundle.model_dump_json(indent=2).encode("utf-8"))
    return bundle
