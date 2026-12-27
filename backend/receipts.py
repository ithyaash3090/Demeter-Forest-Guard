"""Cryptographic decision receipts, HMAC verification, and sync checkpointing."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from .models import (
    CaseReceiptAuditResponse,
    DecisionRecord,
    SignedDecisionReceipt,
    SyncCheckpointListResponse,
    SyncCheckpointRecord,
)

GENESIS_RECEIPT_HASH = "0" * 64
REQUIRED_RECEIPT_TRIGGERS: tuple[str, ...] = (
    "prevent_receipt_update",
    "prevent_receipt_delete",
    "prevent_checkpoint_update",
    "prevent_checkpoint_delete",
)


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_signing_key(signing_key: str | None = None) -> str | None:
    """Resolve optional HMAC receipt key from explicit argument or DEMETER_RECEIPT_KEY env."""
    if signing_key is not None:
        cleaned = signing_key.strip()
        return cleaned or None
    env_key = os.getenv("DEMETER_RECEIPT_KEY", "").strip()
    return env_key or None


def compute_decision_payload_sha256(decision: DecisionRecord) -> str:
    """Compute canonical SHA-256 digest over immutable reviewer decision fields."""
    return _canonical_sha256(
        {
            "decision_id": decision.decision_id,
            "case_id": decision.case_id,
            "action": decision.action,
            "reviewer": decision.reviewer,
            "reason": decision.reason,
            "notes": decision.notes,
            "evidence_version": decision.evidence_version,
            "created_at": decision.created_at,
        }
    )


def compute_chain_link_sha256(previous_chain_sha256: str, payload_sha256: str) -> str:
    """Chain a decision digest onto the prior receipt hash for tamper evidence."""
    return _canonical_sha256(
        {
            "previous_chain_sha256": previous_chain_sha256,
            "payload_sha256": payload_sha256,
        }
    )


def compute_receipt_hmac(chain_sha256: str, key: str) -> str:
    """Compute keyed HMAC-SHA256 authentication tag over a chained receipt hash."""
    return hmac.new(key.encode("utf-8"), chain_sha256.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_receipt_triggers(conn: sqlite3.Connection) -> bool:
    """Verify all receipt and sync checkpoint SQLite immutability triggers exist."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger'"
    ).fetchall()
    present = {str(r[0]) for r in rows}
    return set(REQUIRED_RECEIPT_TRIGGERS).issubset(present)


def _row_to_receipt(row: sqlite3.Row) -> SignedDecisionReceipt:
    return SignedDecisionReceipt(
        receipt_id=int(row["receipt_id"]),
        decision_id=int(row["decision_id"]),
        case_id=str(row["case_id"]),
        evidence_version=int(row["evidence_version"]),
        payload_sha256=str(row["payload_sha256"]),
        previous_chain_sha256=str(row["previous_chain_sha256"]),
        chain_sha256=str(row["chain_sha256"]),
        signature_scheme=row["signature_scheme"],
        receipt_hmac_sha256=row["receipt_hmac_sha256"],
        issued_at=str(row["issued_at"]),
    )


def issue_decision_receipt(
    conn: sqlite3.Connection,
    decision: DecisionRecord,
    *,
    signing_key: str | None = None,
) -> SignedDecisionReceipt:
    """Issue and persist an immutable chained receipt for a newly committed decision."""
    prev_row = conn.execute(
        """
        SELECT chain_sha256
        FROM decision_receipts
        WHERE case_id = ?
        ORDER BY receipt_id DESC
        LIMIT 1
        """,
        (decision.case_id,),
    ).fetchone()
    previous_chain = str(prev_row[0]) if prev_row is not None else GENESIS_RECEIPT_HASH

    payload_sha = compute_decision_payload_sha256(decision)
    chain_sha = compute_chain_link_sha256(previous_chain, payload_sha)
    resolved_key = resolve_signing_key(signing_key)
    scheme = "hmac-sha256" if resolved_key else "sha256-chain"
    tag = compute_receipt_hmac(chain_sha, resolved_key) if resolved_key else None
    issued_at = decision.created_at or _now_iso()

    cursor = conn.execute(
        """
        INSERT INTO decision_receipts (
            decision_id, case_id, evidence_version, payload_sha256,
            previous_chain_sha256, chain_sha256, signature_scheme,
            receipt_hmac_sha256, issued_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision.decision_id,
            decision.case_id,
            decision.evidence_version,
            payload_sha,
            previous_chain,
            chain_sha,
            scheme,
            tag,
            issued_at,
        ),
    )
    return SignedDecisionReceipt(
        receipt_id=int(cursor.lastrowid),
        decision_id=decision.decision_id,
        case_id=decision.case_id,
        evidence_version=decision.evidence_version,
        payload_sha256=payload_sha,
        previous_chain_sha256=previous_chain,
        chain_sha256=chain_sha,
        signature_scheme=scheme,
        receipt_hmac_sha256=tag,
        issued_at=issued_at,
    )


def verify_case_receipt_chain(
    conn: sqlite3.Connection,
    case_id: str,
    *,
    signing_key: str | None = None,
) -> CaseReceiptAuditResponse | None:
    """Verify every recorded decision for case_id has an intact, untampered receipt chain."""
    case_exists = conn.execute(
        "SELECT 1 FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if case_exists is None:
        return None

    decision_rows = conn.execute(
        """
        SELECT decision_id, case_id, action, reviewer, reason, notes, evidence_version, created_at
        FROM decisions
        WHERE case_id = ?
        ORDER BY decision_id ASC
        """,
        (case_id,),
    ).fetchall()
    decisions = [
        DecisionRecord(
            decision_id=int(r["decision_id"]),
            case_id=str(r["case_id"]),
            action=r["action"],
            reviewer=str(r["reviewer"]),
            reason=str(r["reason"]),
            notes=str(r["notes"]),
            evidence_version=int(r["evidence_version"]),
            created_at=str(r["created_at"]),
        )
        for r in decision_rows
    ]

    receipt_rows = conn.execute(
        """
        SELECT receipt_id, decision_id, case_id, evidence_version, payload_sha256,
               previous_chain_sha256, chain_sha256, signature_scheme,
               receipt_hmac_sha256, issued_at
        FROM decision_receipts
        WHERE case_id = ?
        ORDER BY receipt_id ASC
        """,
        (case_id,),
    ).fetchall()
    receipts = [_row_to_receipt(r) for r in receipt_rows]
    by_decision_id = {r.decision_id: r for r in receipts}

    resolved_key = resolve_signing_key(signing_key)
    missing_ids: list[int] = []
    tampered_ids: list[int] = []
    expected_prev = GENESIS_RECEIPT_HASH
    hmac_checks: list[bool] = []

    for dec in decisions:
        rec = by_decision_id.get(dec.decision_id)
        if rec is None:
            missing_ids.append(dec.decision_id)
            continue

        expected_payload = compute_decision_payload_sha256(dec)
        expected_chain = compute_chain_link_sha256(expected_prev, expected_payload)
        if (
            rec.payload_sha256 != expected_payload
            or rec.previous_chain_sha256 != expected_prev
            or rec.chain_sha256 != expected_chain
            or rec.evidence_version != dec.evidence_version
        ):
            tampered_ids.append(dec.decision_id)

        if rec.signature_scheme == "hmac-sha256":
            if resolved_key is None or rec.receipt_hmac_sha256 is None:
                hmac_checks.append(False)
                tampered_ids.append(dec.decision_id)
            else:
                expected_hmac = compute_receipt_hmac(rec.chain_sha256, resolved_key)
                ok = hmac.compare_digest(rec.receipt_hmac_sha256, expected_hmac)
                hmac_checks.append(ok)
                if not ok:
                    tampered_ids.append(dec.decision_id)
        expected_prev = rec.chain_sha256

    triggers_ok = verify_receipt_triggers(conn)
    hmac_status: bool | None = all(hmac_checks) if hmac_checks else None
    unique_tampered = sorted(set(tampered_ids))
    chain_head = receipts[-1].chain_sha256 if receipts else GENESIS_RECEIPT_HASH
    all_verified = (
        triggers_ok
        and not missing_ids
        and not unique_tampered
        and len(receipts) == len(decisions)
        and (hmac_status is not False)
    )
    return CaseReceiptAuditResponse(
        case_id=case_id,
        decision_count=len(decisions),
        receipt_count=len(receipts),
        missing_receipt_ids=missing_ids,
        tampered_receipt_ids=unique_tampered,
        receipt_triggers_verified=triggers_ok,
        chain_head_sha256=chain_head,
        hmac_verified=hmac_status,
        all_verified=all_verified,
        receipts=receipts,
    )


def compute_db_state_digest(conn: sqlite3.Connection, db_path: Path | None = None) -> tuple[str, int, int, str]:
    """Return (db_sha256, case_count, decision_count, head_chain_sha256)."""
    case_count = int(conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0])
    decision_count = int(conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])
    latest_row = conn.execute(
        "SELECT chain_sha256 FROM decision_receipts ORDER BY receipt_id DESC LIMIT 1"
    ).fetchone()
    head_chain = str(latest_row[0]) if latest_row is not None else GENESIS_RECEIPT_HASH

    if db_path is not None and db_path.is_file():
        db_sha256 = hashlib.sha256(db_path.read_bytes()).hexdigest()
    else:
        db_sha256 = _canonical_sha256(
            {
                "case_count": case_count,
                "decision_count": decision_count,
                "head_chain_sha256": head_chain,
            }
        )
    return db_sha256, case_count, decision_count, head_chain


def record_sync_checkpoint(
    conn: sqlite3.Connection,
    *,
    target_store: str,
    verified_by: str,
    db_path: Path | None = None,
) -> SyncCheckpointRecord:
    """Persist an append-only sync watermark checkpoint after verifying state counts."""
    clean_store = target_store.strip()
    clean_verifier = verified_by.strip()
    if not clean_store or not clean_verifier:
        raise ValueError("target_store and verified_by must not be blank")

    db_sha256, case_count, decision_count, head_chain = compute_db_state_digest(conn, db_path)
    created_at = _now_iso()
    cursor = conn.execute(
        """
        INSERT INTO sync_checkpoints (
            target_store, db_sha256, case_count, decision_count,
            head_chain_sha256, verified_by, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            clean_store,
            db_sha256,
            case_count,
            decision_count,
            head_chain,
            clean_verifier,
            created_at,
        ),
    )
    return SyncCheckpointRecord(
        checkpoint_id=int(cursor.lastrowid),
        target_store=clean_store,
        db_sha256=db_sha256,
        case_count=case_count,
        decision_count=decision_count,
        head_chain_sha256=head_chain,
        verified_by=clean_verifier,
        created_at=created_at,
    )


def list_sync_checkpoints(conn: sqlite3.Connection) -> SyncCheckpointListResponse:
    """List recorded sync checkpoints ordered chronologically newest-first."""
    rows = conn.execute(
        """
        SELECT checkpoint_id, target_store, db_sha256, case_count, decision_count,
               head_chain_sha256, verified_by, created_at
        FROM sync_checkpoints
        ORDER BY checkpoint_id DESC
        """
    ).fetchall()
    checkpoints = [
        SyncCheckpointRecord(
            checkpoint_id=int(r["checkpoint_id"]),
            target_store=str(r["target_store"]),
            db_sha256=str(r["db_sha256"]),
            case_count=int(r["case_count"]),
            decision_count=int(r["decision_count"]),
            head_chain_sha256=str(r["head_chain_sha256"]),
            verified_by=str(r["verified_by"]),
            created_at=str(r["created_at"]),
        )
        for r in rows
    ]
    return SyncCheckpointListResponse(
        total_checkpoints=len(checkpoints),
        checkpoints=checkpoints,
    )
