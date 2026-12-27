"""Resumable refresh jobs, stale-feed alerts, secret isolation, backup & checksum parity."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .db import utc_now_iso

SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key|token|secret|password|authorization)=([^&\s\"']+)", re.IGNORECASE),
)


@dataclass(frozen=True)
class RefreshCheckpoint:
    """Persisted resumable cursor for an external alert or evidence feed job."""

    feed_name: str
    cursor: str
    last_success_at: str | None
    status: str
    retry_count: int
    last_error: str | None


@dataclass(frozen=True)
class BackupVerificationResult:
    """Result of backing up SQLite, verifying integrity, and validating rollback."""

    backup_path: str
    backup_sha256: str
    integrity_ok: bool
    case_count: int
    rollback_verified: bool


def redact_secrets(text: str) -> str:
    """Strip bearer tokens, API keys, and query secrets from diagnostic messages."""
    redacted = SECRET_PATTERNS[0].sub(r"\1[REDACTED]", text)
    redacted = SECRET_PATTERNS[1].sub(r"\1=[REDACTED]", redacted)
    return redacted


def run_resumable_refresh(
    conn: sqlite3.Connection,
    *,
    feed_name: str,
    items: list[str],
    processor: Callable[[str], None],
) -> RefreshCheckpoint:
    """Process feed items incrementally from the last stored cursor checkpoint."""
    row = conn.execute(
        """
        SELECT cursor, retry_count
        FROM refresh_jobs
        WHERE feed_name = ?
        ORDER BY job_id DESC
        LIMIT 1
        """,
        (feed_name,),
    ).fetchone()
    last_cursor = row["cursor"] if row is not None else ""
    start_idx = items.index(last_cursor) + 1 if last_cursor in items else 0
    retries = int(row["retry_count"]) if row is not None else 0
    cursor = last_cursor

    for item in items[start_idx:]:
        try:
            processor(item)
            cursor = item
        except PermissionError as exc:
            msg = redact_secrets(f"Blocked source ({exc})")
            conn.execute(
                """
                INSERT INTO refresh_jobs (feed_name, cursor, last_success_at, status, retry_count, last_error, updated_at)
                VALUES (?, ?, NULL, 'blocked', ?, ?, ?)
                """,
                (feed_name, cursor, retries + 1, msg, utc_now_iso()),
            )
            return RefreshCheckpoint(
                feed_name=feed_name,
                cursor=cursor,
                last_success_at=None,
                status="blocked",
                retry_count=retries + 1,
                last_error=msg,
            )
        except Exception as exc:  # noqa: BLE001
            msg = redact_secrets(str(exc))
            conn.execute(
                """
                INSERT INTO refresh_jobs (feed_name, cursor, last_success_at, status, retry_count, last_error, updated_at)
                VALUES (?, ?, NULL, 'interrupted', ?, ?, ?)
                """,
                (feed_name, cursor, retries + 1, msg, utc_now_iso()),
            )
            return RefreshCheckpoint(
                feed_name=feed_name,
                cursor=cursor,
                last_success_at=None,
                status="interrupted",
                retry_count=retries + 1,
                last_error=msg,
            )

    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO refresh_jobs (feed_name, cursor, last_success_at, status, retry_count, last_error, updated_at)
        VALUES (?, ?, ?, 'completed', ?, NULL, ?)
        """,
        (feed_name, cursor, now, retries, now),
    )
    return RefreshCheckpoint(
        feed_name=feed_name,
        cursor=cursor,
        last_success_at=now,
        status="completed",
        retry_count=retries,
        last_error=None,
    )


def evaluate_feed_freshness(
    conn: sqlite3.Connection,
    *,
    expected_feeds: tuple[str, ...] = ("INPE_DETER", "GLAD", "RADD"),
    stale_after_hours: int = 24,
    now_utc: datetime | None = None,
) -> dict:
    """Detect stale or blocked external feeds without failing silent."""
    now = now_utc or datetime.now(UTC)
    cutoff = now - timedelta(hours=stale_after_hours)
    alerts: list[dict] = []

    for feed in expected_feeds:
        row = conn.execute(
            """
            SELECT cursor, last_success_at, status, retry_count, last_error, updated_at
            FROM refresh_jobs
            WHERE feed_name = ?
            ORDER BY job_id DESC
            LIMIT 1
            """,
            (feed,),
        ).fetchone()
        if row is None:
            alerts.append({"feed_name": feed, "state": "never_run", "stale": True, "detail": "No refresh recorded."})
            continue

        last_ok = row["last_success_at"]
        is_blocked = row["status"] == "blocked"
        is_stale = True
        if last_ok:
            parsed = datetime.fromisoformat(last_ok)
            is_stale = parsed < cutoff
        alerts.append(
            {
                "feed_name": feed,
                "state": row["status"],
                "stale": is_stale or is_blocked,
                "last_success_at": last_ok,
                "cursor": row["cursor"],
                "retry_count": int(row["retry_count"]),
                "last_error": redact_secrets(row["last_error"]) if row["last_error"] else None,
            }
        )

    return {
        "stale_after_hours": stale_after_hours,
        "has_stale_or_blocked": any(a["stale"] for a in alerts),
        "feeds": alerts,
    }


def backup_and_verify_rollback(source_db: Path, backup_path: Path) -> BackupVerificationResult:
    """Create a consistent SQLite online backup, verify integrity, and validate restore."""
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source_db)) as src, closing(sqlite3.connect(backup_path)) as dst:
        src.backup(dst)

    digest = hashlib.sha256(backup_path.read_bytes()).hexdigest()
    with closing(sqlite3.connect(backup_path)) as check_conn:
        integrity = check_conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        case_count = int(check_conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0])

    # Verify rollback against a temporary copy without risking the live database.
    restore_probe = backup_path.with_suffix(".restore-probe.sqlite3")
    try:
        restore_probe.write_bytes(backup_path.read_bytes())
        with closing(sqlite3.connect(restore_probe)) as probe:
            restored_count = int(probe.execute("SELECT COUNT(*) FROM cases").fetchone()[0])
            rollback_ok = integrity and (restored_count == case_count)
    finally:
        if restore_probe.exists():
            restore_probe.unlink()

    return BackupVerificationResult(
        backup_path=str(backup_path),
        backup_sha256=digest,
        integrity_ok=integrity,
        case_count=case_count,
        rollback_verified=rollback_ok,
    )


def compare_manifest_checksums(local_manifest: dict[str, str], hosted_manifest: dict[str, str]) -> dict:
    """Compare SHA-256 checksum maps between local staged assets and hosted/staging manifest."""
    missing_hosted = sorted(k for k in local_manifest if k not in hosted_manifest)
    mismatched = sorted(
        k for k in local_manifest if k in hosted_manifest and local_manifest[k] != hosted_manifest[k]
    )
    extra_hosted = sorted(k for k in hosted_manifest if k not in local_manifest)
    return {
        "parity_ok": not missing_hosted and not mismatched,
        "checked_files": len(local_manifest),
        "missing_in_hosted": missing_hosted,
        "mismatched_checksums": mismatched,
        "extra_in_hosted": extra_hosted,
    }


def export_operations_report(result: RefreshCheckpoint | BackupVerificationResult) -> dict:
    """Convert dataclass results to plain JSON-serializable dicts."""
    return asdict(result)
