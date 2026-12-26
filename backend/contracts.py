"""Cross-module Phase 1 contract validators bridging imagery/, backend/, and frontend/."""

from __future__ import annotations

from datetime import date

from imagery.evidence import validate_sequence

EXPECTED_SITE_IDS = ("BR051", "BR012", "BR021")
EXPECTED_DEMO_CASE_IDS = ("SIM-CLEAR", "SIM-CLOUD")
REQUIRED_MANIFEST_KEYS = (
    "case_id",
    "source",
    "version",
    "alert_date",
    "frames",
    "overlays",
    "hectares",
    "metrics",
)


def validate_imagery_manifest_alignment(manifest: dict) -> None:
    """Validate that an imagery manifest satisfies imagery/README.md and API contracts."""
    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"Imagery manifest missing required keys: {missing}")

    validate_sequence(manifest["frames"])
    alert_dt = date.fromisoformat(manifest["alert_date"])
    for frame in manifest["frames"]:
        if date.fromisoformat(frame["acquired"]) == alert_dt:
            raise ValueError("alert_date must remain distinct from acquisition dates")

    metrics = manifest["metrics"]
    for raw_key in ("coverage_ab", "coverage_followup", "persistence", "flagged", "visible", "persistent", "state"):
        if raw_key not in metrics:
            raise ValueError(f"Imagery metrics missing '{raw_key}'")


def validate_frontend_sites_alignment(sites_index: dict) -> None:
    """Validate that frontend/src/sites.json preserves expected case IDs and A/B/C dates."""
    for site_id in EXPECTED_SITE_IDS:
        if site_id not in sites_index:
            raise ValueError(f"frontend/src/sites.json missing site '{site_id}'")
        entry = sites_index[site_id]
        if entry.get("case_id") != site_id:
            raise ValueError(f"Site '{site_id}' has mismatched case_id={entry.get('case_id')!r}")
        if not entry.get("source") or not isinstance(entry.get("version"), int):
            raise ValueError(f"Site '{site_id}' missing source or integer version")

        frames = entry.get("frames", [])
        if [f.get("role") for f in frames] != ["A", "B", "C"]:
            raise ValueError(f"Site '{site_id}' frames must follow A, B, C order")
        dates = [date.fromisoformat(f["acquired"]) for f in frames]
        if not (dates[0] < dates[1] < dates[2]):
            raise ValueError(f"Site '{site_id}' frame dates must satisfy A < B < C")
