"""Same-orbit terrain-corrected Sentinel-1 VV/VH radar support for optically clouded sites.

Validates orbit, pass direction, and terrain-corrected grid geometry, masks layover,
shadow, and nodata pixels, and preserves existing optical quality holds until radar
validation explicitly succeeds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DEFAULT_VH_DROP_DB = 2.0
DEFAULT_VV_DROP_DB = 1.5
MIN_RADAR_USABLE_FRACTION = 0.70


@dataclass(frozen=True)
class Sentinel1Observation:
    """Single terrain-corrected Sentinel-1 IW GRD acquisition window."""

    acquired: str
    relative_orbit: int
    pass_direction: str
    crs: str
    transform: tuple[float, float, float, float, float, float]
    shape: tuple[int, int]
    vv_db: np.ndarray
    vh_db: np.ndarray
    layover_shadow_mask: np.ndarray
    nodata_mask: np.ndarray


@dataclass(frozen=True)
class RadarComparisonResult:
    """Paired same-orbit Sentinel-1 change evaluation and optical hold gate decision."""

    case_id: str
    optical_queue_state: str
    radar_validated: bool
    preserve_optical_hold: bool
    relative_orbit: int | None
    pass_direction: str | None
    total_pixels: int
    usable_pixels: int
    usable_fraction: float
    layover_excluded_pixels: int
    nodata_excluded_pixels: int
    changed_pixels: int | None
    changed_fraction: float | None
    reason: str


def evaluate_same_orbit_radar(
    *,
    case_id: str,
    optical_queue_state: str,
    before: Sentinel1Observation | None,
    after: Sentinel1Observation | None,
    vh_drop_threshold_db: float = DEFAULT_VH_DROP_DB,
    vv_drop_threshold_db: float = DEFAULT_VV_DROP_DB,
) -> RadarComparisonResult:
    """Compare terrain-corrected same-orbit VV/VH windows without relaxing unvalidated holds."""
    hold = optical_queue_state == "needs_clearer_imagery"
    if before is None or after is None:
        return RadarComparisonResult(
            case_id=case_id,
            optical_queue_state=optical_queue_state,
            radar_validated=False,
            preserve_optical_hold=hold,
            relative_orbit=None,
            pass_direction=None,
            total_pixels=0,
            usable_pixels=0,
            usable_fraction=0.0,
            layover_excluded_pixels=0,
            nodata_excluded_pixels=0,
            changed_pixels=None,
            changed_fraction=None,
            reason="Unavailable Sentinel-1 before/after pair; optical hold preserved.",
        )

    if before.relative_orbit != after.relative_orbit or before.pass_direction != after.pass_direction:
        raise ValueError(
            "Sentinel-1 comparison requires identical relative_orbit and pass_direction"
        )
    if before.crs != after.crs or before.transform != after.transform or before.shape != after.shape:
        raise ValueError("Sentinel-1 terrain-corrected grids must match across both acquisitions")
    if before.acquired >= after.acquired:
        raise ValueError("Sentinel-1 after observation must follow before observation")

    for obs in (before, after):
        for arr in (obs.vv_db, obs.vh_db, obs.layover_shadow_mask, obs.nodata_mask):
            if np.asarray(arr).shape != before.shape:
                raise ValueError("All Sentinel-1 bands and masks must match declared observation shape")

    layover = np.asarray(before.layover_shadow_mask, dtype=bool) | np.asarray(
        after.layover_shadow_mask, dtype=bool
    )
    nodata = (
        np.asarray(before.nodata_mask, dtype=bool)
        | np.asarray(after.nodata_mask, dtype=bool)
        | ~np.isfinite(before.vv_db)
        | ~np.isfinite(after.vv_db)
        | ~np.isfinite(before.vh_db)
        | ~np.isfinite(after.vh_db)
    )
    usable = ~layover & ~nodata
    total = int(usable.size)
    usable_count = int(usable.sum())
    usable_frac = usable_count / total if total else 0.0

    if usable_frac < MIN_RADAR_USABLE_FRACTION:
        return RadarComparisonResult(
            case_id=case_id,
            optical_queue_state=optical_queue_state,
            radar_validated=False,
            preserve_optical_hold=hold,
            relative_orbit=before.relative_orbit,
            pass_direction=before.pass_direction,
            total_pixels=total,
            usable_pixels=usable_count,
            usable_fraction=usable_frac,
            layover_excluded_pixels=int(layover.sum()),
            nodata_excluded_pixels=int(nodata.sum()),
            changed_pixels=None,
            changed_fraction=None,
            reason="Usable radar coverage after layover/nodata exclusion is below 70%; hold kept.",
        )

    vh_drop = np.asarray(before.vh_db, dtype=np.float64) - np.asarray(after.vh_db, dtype=np.float64)
    vv_drop = np.asarray(before.vv_db, dtype=np.float64) - np.asarray(after.vv_db, dtype=np.float64)
    changed = usable & ((vh_drop >= vh_drop_threshold_db) | (vv_drop >= vv_drop_threshold_db))
    changed_count = int(changed.sum())

    return RadarComparisonResult(
        case_id=case_id,
        optical_queue_state=optical_queue_state,
        radar_validated=True,
        preserve_optical_hold=hold,
        relative_orbit=before.relative_orbit,
        pass_direction=before.pass_direction,
        total_pixels=total,
        usable_pixels=usable_count,
        usable_fraction=usable_frac,
        layover_excluded_pixels=int(layover.sum()),
        nodata_excluded_pixels=int(nodata.sum()),
        changed_pixels=changed_count,
        changed_fraction=changed_count / usable_count if usable_count else 0.0,
        reason="Same-orbit Sentinel-1 backscatter validated while keeping optical hold metadata.",
    )


def export_radar_summary(result: RadarComparisonResult) -> dict:
    """Serialize radar result for case inspection."""
    return asdict(result)
