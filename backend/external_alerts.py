"""External alert feed ingestion for INPE DETER, UMD GLAD, and WUR RADD.

Preserves stable external identifiers, source geometries, separate observation vs
fetch timestamps, provider permissions, and immutable revisions while preventing
overlapping replays from inflating case repeat-date or priority scores.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from .db import utc_now_iso

FEED_PERMISSIONS = {
    "INPE_DETER": "INPE TerraBrasilis DETER public open data (attribution required)",
    "GLAD": "UMD GLAD Landsat/S2 alerts (authorized GFW Data API key required)",
    "RADD": "WUR RADD Sentinel-1 radar alerts (authorized GFW Data API key required)",
}

CONFIDENCE_MAP = {
    "1": "nominal",
    "2": "nominal",
    "3": "high",
    "4": "highest",
    "low": "nominal",
    "nominal": "nominal",
    "medium": "high",
    "high": "high",
    "highest": "highest",
}


@dataclass(frozen=True)
class NormalizedExternalAlert:
    """Canonical representation across DETER, GLAD, and RADD alert feeds."""

    feed_name: str
    external_id: str
    case_id: str | None
    alert_class: str
    confidence_class: str
    geometry: dict
    observed_at: str
    fetched_at: str
    provider_permission: str


def _normalize_date_str(value: str) -> str:
    cleaned = str(value).strip()
    if len(cleaned) >= 10:
        cleaned = cleaned[:10]
    datetime.fromisoformat(cleaned)
    return cleaned


def _normalize_confidence(raw: object) -> str:
    key = str(raw or "nominal").strip().lower()
    return CONFIDENCE_MAP.get(key, "nominal")


def normalize_deter_record(
    record: dict,
    *,
    case_id: str | None = None,
    fetched_at: str | None = None,
) -> NormalizedExternalAlert:
    """Normalize an INPE DETER feature or record without collapsing dates."""
    external_id = str(
        record.get("external_id")
        or record.get("gid")
        or record.get("id")
        or ""
    ).strip()
    if not external_id:
        raise ValueError("DETER alert missing stable external identifier")

    alert_class = str(record.get("classname") or record.get("alert_class") or "UNCLASSIFIED").strip()
    observed = _normalize_date_str(
        record.get("view_date") or record.get("observed_at") or record.get("alert_date") or ""
    )
    geometry = record.get("geometry")
    if not isinstance(geometry, dict) or not geometry.get("type"):
        raise ValueError(f"DETER alert '{external_id}' requires GeoJSON geometry")

    return NormalizedExternalAlert(
        feed_name="INPE_DETER",
        external_id=external_id,
        case_id=case_id or record.get("case_id"),
        alert_class=alert_class,
        confidence_class="high" if alert_class.upper() == "DESMATAMENTO_CR" else "nominal",
        geometry=geometry,
        observed_at=observed,
        fetched_at=fetched_at or utc_now_iso(),
        provider_permission=FEED_PERMISSIONS["INPE_DETER"],
    )


def normalize_glad_radd_record(
    feed_name: str,
    record: dict,
    *,
    case_id: str | None = None,
    fetched_at: str | None = None,
) -> NormalizedExternalAlert:
    """Normalize an authorized GLAD or RADD alert into canonical external alert storage."""
    feed = feed_name.strip().upper()
    if feed not in {"GLAD", "RADD"}:
        raise ValueError(f"Unsupported feed '{feed_name}'; expected GLAD or RADD")

    external_id = str(record.get("external_id") or record.get("alert_id") or record.get("id") or "").strip()
    if not external_id:
        raise ValueError(f"{feed} alert missing stable external identifier")

    observed = _normalize_date_str(
        record.get("sensor_date") or record.get("observed_at") or record.get("alert_date") or ""
    )
    confidence = _normalize_confidence(record.get("confidence") or record.get("confidence_class"))
    geometry = record.get("geometry")
    if not isinstance(geometry, dict) or not geometry.get("type"):
        raise ValueError(f"{feed} alert '{external_id}' requires GeoJSON geometry")

    return NormalizedExternalAlert(
        feed_name=feed,
        external_id=external_id,
        case_id=case_id or record.get("case_id"),
        alert_class=str(record.get("alert_class") or f"{feed}_ALERT").strip(),
        confidence_class=confidence,
        geometry=geometry,
        observed_at=observed,
        fetched_at=fetched_at or utc_now_iso(),
        provider_permission=FEED_PERMISSIONS[feed],
    )


def reconcile_external_alerts(
    conn: sqlite3.Connection,
    alerts: list[NormalizedExternalAlert],
) -> dict:
    """Deduplicate overlapping refreshes idempotently and append revisions on changes."""
    inserted = 0
    revised = 0
    unchanged = 0
    seen_keys: set[tuple[str, str]] = set()
    now = utc_now_iso()

    for alert in alerts:
        key = (alert.feed_name, alert.external_id)
        if key in seen_keys:
            unchanged += 1
            continue
        seen_keys.add(key)

        geom_json = json.dumps(alert.geometry, sort_keys=True, separators=(",", ":"))
        existing = conn.execute(
            """
            SELECT alert_class, confidence_class, geometry_json, observed_at, revision_no
            FROM external_alerts
            WHERE feed_name = ? AND external_id = ?
            """,
            (alert.feed_name, alert.external_id),
        ).fetchone()

        if existing is None:
            conn.execute(
                """
                INSERT INTO external_alerts (
                    feed_name, external_id, case_id, alert_class, confidence_class,
                    geometry_json, observed_at, fetched_at, provider_permission, revision_no
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    alert.feed_name,
                    alert.external_id,
                    alert.case_id,
                    alert.alert_class,
                    alert.confidence_class,
                    geom_json,
                    alert.observed_at,
                    alert.fetched_at,
                    alert.provider_permission,
                ),
            )
            conn.execute(
                """
                INSERT INTO external_alert_revisions (
                    feed_name, external_id, revision_no, alert_class, confidence_class,
                    geometry_json, observed_at, fetched_at, recorded_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.feed_name,
                    alert.external_id,
                    alert.alert_class,
                    alert.confidence_class,
                    geom_json,
                    alert.observed_at,
                    alert.fetched_at,
                    now,
                ),
            )
            inserted += 1
            continue

        same_payload = (
            existing["alert_class"] == alert.alert_class
            and existing["confidence_class"] == alert.confidence_class
            and existing["geometry_json"] == geom_json
            and existing["observed_at"] == alert.observed_at
        )
        if same_payload:
            unchanged += 1
            continue

        next_rev = int(existing["revision_no"]) + 1
        conn.execute(
            """
            UPDATE external_alerts
            SET case_id = COALESCE(?, case_id),
                alert_class = ?,
                confidence_class = ?,
                geometry_json = ?,
                observed_at = ?,
                fetched_at = ?,
                revision_no = ?
            WHERE feed_name = ? AND external_id = ?
            """,
            (
                alert.case_id,
                alert.alert_class,
                alert.confidence_class,
                geom_json,
                alert.observed_at,
                alert.fetched_at,
                next_rev,
                alert.feed_name,
                alert.external_id,
            ),
        )
        conn.execute(
            """
            INSERT INTO external_alert_revisions (
                feed_name, external_id, revision_no, alert_class, confidence_class,
                geometry_json, observed_at, fetched_at, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.feed_name,
                alert.external_id,
                next_rev,
                alert.alert_class,
                alert.confidence_class,
                geom_json,
                alert.observed_at,
                alert.fetched_at,
                now,
            ),
        )
        revised += 1

    return {
        "inserted": inserted,
        "revised": revised,
        "unchanged": unchanged,
        "total_processed": len(alerts),
    }


def fetch_with_retry_and_credentials(
    *,
    feed_name: str,
    api_key: str | None,
    fetcher: Callable[[], list[dict]],
    max_attempts: int = 3,
    backoff_seconds: float = 0.0,
) -> dict:
    """Fetch an authorized feed with bounded retries and safe missing-credential handling."""
    feed = feed_name.strip().upper()
    if feed in {"GLAD", "RADD"} and not (api_key and api_key.strip()):
        return {
            "feed_name": feed,
            "status": "credentials_unavailable",
            "attempts": 0,
            "records": [],
            "provider_permission": FEED_PERMISSIONS[feed],
            "freshness_utc": None,
            "error": "Missing authorized provider credentials; keeping existing alerts unchanged.",
        }

    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            records = fetcher()
            return {
                "feed_name": feed,
                "status": "ok",
                "attempts": attempt,
                "records": records,
                "provider_permission": FEED_PERMISSIONS.get(feed, "Custom feed"),
                "freshness_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts and backoff_seconds > 0:
                time.sleep(backoff_seconds)

    return {
        "feed_name": feed,
        "status": "outage",
        "attempts": max_attempts,
        "records": [],
        "provider_permission": FEED_PERMISSIONS.get(feed, "Custom feed"),
        "freshness_utc": None,
        "error": last_error,
    }


def list_case_external_alerts(conn: sqlite3.Connection, case_id: str) -> list[dict]:
    """Return normalized external alerts and revision counts linked to a case."""
    rows = conn.execute(
        """
        SELECT feed_name, external_id, alert_class, confidence_class, geometry_json,
               observed_at, fetched_at, provider_permission, revision_no
        FROM external_alerts
        WHERE case_id = ?
        ORDER BY observed_at DESC, feed_name ASC, external_id ASC
        """,
        (case_id,),
    ).fetchall()
    return [
        {
            "feed_name": row["feed_name"],
            "external_id": row["external_id"],
            "alert_class": row["alert_class"],
            "confidence_class": row["confidence_class"],
            "geometry": json.loads(row["geometry_json"]),
            "observed_at": row["observed_at"],
            "fetched_at": row["fetched_at"],
            "provider_permission": row["provider_permission"],
            "revision_no": int(row["revision_no"]),
        }
        for row in rows
    ]


def export_normalized_alert(alert: NormalizedExternalAlert) -> dict:
    """Serialize a normalized alert into JSON-safe dictionary form."""
    return asdict(alert)
