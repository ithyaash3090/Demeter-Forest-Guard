"""Dated forest baselines and exclusion masks using Hansen GFC & INPE PRODES references.

Excludes old prior clearings, surface water (SCL=6), and non-forest cover
below the canopy threshold, preserves annual uncertainty and input hashes, and
audits region overlap across BR051 and all ten Brazilian July regions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .previews import classify
from .spectral import ADDITIONAL_SITES_PATH, PRIMARY_SITES_PATH

MIN_CANOPY_PCT = 30
WATER_SCL_CLASS = 6


@dataclass(frozen=True)
class ForestBaselineSummary:
    """Pixel-level forest eligibility breakdown, exclusions, uncertainty, and hashes."""

    case_id: str
    baseline_year: int
    reference_cutoff_year: int | None
    total_pixels: int
    eligible_forest_pixels: int
    excluded_prior_clearing_pixels: int
    excluded_water_pixels: int
    excluded_non_forest_pixels: int
    unknown_reference_pixels: int
    annual_uncertainty_note: str
    attribution: tuple[str, ...]
    input_hashes_sha256: dict[str, str]


def build_forest_baseline_mask(
    *,
    case_id: str,
    baseline_year: int,
    treecover_pct: np.ndarray,
    hansen_lossyear: np.ndarray,
    scl: np.ndarray,
    prodes_prior_clearing: np.ndarray | None = None,
    canopy_threshold_pct: int = MIN_CANOPY_PCT,
    reference_cutoff_year: int | None = 2024,
    input_hashes: dict[str, str] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], ForestBaselineSummary]:
    """Build an eligible forest mask excluding prior clearing, water, and non-forest.

    Pixels whose reference loss year or canopy cover is unknown remain excluded
    from the confirmed eligible denominator and tracked under ``unknown_reference_pixels``.
    """
    tc = np.asarray(treecover_pct)
    ly = np.asarray(hansen_lossyear)
    scl_arr = np.asarray(scl)
    if tc.shape != ly.shape or tc.shape != scl_arr.shape or tc.ndim != 2 or not tc.size:
        raise ValueError("Canopy, lossyear, and SCL layers must have matching 2D shapes")
    if prodes_prior_clearing is not None and np.asarray(prodes_prior_clearing).shape != tc.shape:
        raise ValueError("PRODES prior clearing mask must match raster shape")

    usable_scl, _ = classify(scl_arr)
    known_tc = np.isfinite(tc) & ~np.ma.getmaskarray(treecover_pct)
    known_ly = np.isfinite(ly) & ~np.ma.getmaskarray(hansen_lossyear)
    known_ref = known_tc & known_ly

    water_mask = scl_arr == WATER_SCL_CLASS
    non_forest_mask = known_tc & (tc < canopy_threshold_pct) & ~water_mask

    # Hansen encodes loss years as 1..24 meaning 2001..2024; 0 means no recorded loss.
    loss_years = np.where((ly > 0) & (ly < 100), 2000 + ly.astype(np.int32), ly.astype(np.int32))
    hansen_prior = known_ly & (loss_years > 0) & (loss_years < baseline_year)
    if prodes_prior_clearing is not None:
        prior_clearing_mask = hansen_prior | np.asarray(prodes_prior_clearing, dtype=bool)
    else:
        prior_clearing_mask = hansen_prior

    eligible = (
        usable_scl
        & known_ref
        & ~water_mask
        & ~non_forest_mask
        & ~prior_clearing_mask
    )
    unknown_ref = ~known_ref

    note = (
        f"Hansen GFC lossyear cutoff is {reference_cutoff_year}; "
        if reference_cutoff_year is not None
        else "No Hansen cutoff supplied; "
    ) + "annual labels carry classification uncertainty and do not establish post-cutoff conditions."

    summary = ForestBaselineSummary(
        case_id=case_id,
        baseline_year=baseline_year,
        reference_cutoff_year=reference_cutoff_year,
        total_pixels=int(tc.size),
        eligible_forest_pixels=int(eligible.sum()),
        excluded_prior_clearing_pixels=int(prior_clearing_mask.sum()),
        excluded_water_pixels=int(water_mask.sum()),
        excluded_non_forest_pixels=int(non_forest_mask.sum()),
        unknown_reference_pixels=int(unknown_ref.sum()),
        annual_uncertainty_note=note,
        attribution=(
            "Hansen Global Forest Change (UMD/GLAD)",
            "INPE PRODES Amazon annual clearing reference",
            "Copernicus Sentinel-2 L2A SCL",
        ),
        input_hashes_sha256=dict(input_hashes or {}),
    )
    exclusions = {
        "prior_clearing": prior_clearing_mask,
        "water": water_mask,
        "non_forest": non_forest_mask,
        "unknown_reference": unknown_ref,
    }
    return eligible, exclusions, summary


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_ten_july_regions(
    *,
    primary_path: Path = PRIMARY_SITES_PATH,
    additional_path: Path = ADDITIONAL_SITES_PATH,
) -> dict:
    """Group BR001-BR100 into their 10 Sentinel-2 tiles/regions and verify BR051 overlap."""
    sites: dict[str, dict] = {}
    if primary_path.is_file():
        sites.update(json.loads(primary_path.read_text(encoding="utf-8")))
    if additional_path.is_file():
        sites.update(json.loads(additional_path.read_text(encoding="utf-8")))

    regions: dict[str, list[str]] = {}
    for idx in range(10):
        start = idx * 10 + 1
        end = start + 9
        region_sites = [f"BR{i:03}" for i in range(start, end + 1) if f"BR{i:03}" in sites]
        if region_sites:
            first_stac = sites[region_sites[0]]["frames"][0]["stac_id"]
            tile = first_stac.split("_")[1] if "_" in first_stac else f"R{idx + 1}"
            regions[f"region_{idx + 1:02d}_{tile}"] = region_sites

    br051_in_region = any("BR051" in members for members in regions.values())
    return {
        "region_count": len(regions),
        "br051_region_verified": br051_in_region,
        "total_july_sites": sum(len(v) for v in regions.values()),
        "regions": regions,
    }


def export_baseline_summary(summary: ForestBaselineSummary) -> dict:
    """Serialize ForestBaselineSummary into JSON-safe dict."""
    return asdict(summary)
