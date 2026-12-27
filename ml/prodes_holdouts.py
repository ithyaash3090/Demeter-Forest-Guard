"""Brazil PRODES geographic-holdout splitter, exclusion guards, and area-bias metrics.

This module implements the separate Brazil PRODES forest-loss evaluation track
for Issue #157. It is intentionally isolated from the frozen Forest-Change v1
benchmark (``ml/forest_change_v1.json``) and the #143-#148 v2 candidate
experiments (``ml/forest_change_v2.json``).

Key invariants enforced here:
- Target PRODES annual clearing strictly within eligible baseline forest.
- Exclude uncertain dates, prior losses, water, non-forest, and future features.
- Separate geographic regions BEFORE any patch or pixel sampling.
- Report held-out precision, recall, F1, IoU, and signed/relative area bias.
- Require real external INPE PRODES labels for real training runs; never
  pretend Sentinel-2 previews or Hansen GFC alone are PRODES training labels.
- Preserve the mandatory RGB fallback and never infer illegality.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from imagery.forest_baseline import MIN_CANOPY_PCT, build_forest_baseline_mask
from imagery.previews import classify
from ml.siamese_unet import BinaryChangeMetrics, metrics_from_counts

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SITES_PATH = REPO_ROOT / "frontend" / "src" / "sites.json"
ADDITIONAL_SITES_PATH = REPO_ROOT / "frontend" / "src" / "additional.json"

PRODES_MODEL_TRACK = "brazil_prodes_holdout_v1"
NO_LEGAL_INFERENCE_NOTICE = (
    "Detections indicate spectral or pixel-level forest-cover change candidates "
    "within baseline forest only and do not establish illegality."
)
EXTERNAL_PRODES_REQUIRED_MSG = (
    "External INPE PRODES annual clearing labels are required for real Brazil "
    "forest-loss model training. The bundled 102-site Sentinel-2 previews and "
    "Hansen GFC (through 2024) do not include PRODES training labels."
)

SplitName = Literal["train", "val", "test"]
LabelSource = Literal[
    "external_inpe_prodes",
    "synthetic_smoke_fixture",
    "unavailable",
]


class ProdesHoldoutError(ValueError):
    """Raised when a geographic-holdout or mask contract is violated."""


class TemporalLeakageError(ProdesHoldoutError):
    """Raised when an input feature postdates the target cutoff or has bad chronology."""


class ExternalProdesLabelsRequiredError(RuntimeError):
    """Raised when real training/eval is requested without external PRODES labels."""


class ProdesSourceAttribution(BaseModel):
    """Attribution, reference dates, and known scope limits for PRODES runs."""

    source_name: str = Field(default="INPE PRODES Amazon", min_length=1)
    prodes_reference_epoch: str = Field(
        default="annual_august_to_july", min_length=1
    )
    hansen_gfc_cutoff_year: int | None = 2024
    attribution: tuple[str, ...] = (
        "INPE PRODES Amazon annual deforestation reference (external label input)",
        "Copernicus Sentinel-2 L2A (modified Copernicus Sentinel data)",
        "Hansen Global Forest Change (UMD/GLAD) baseline canopy & prior-loss cutoff",
    )
    limitations: tuple[str, ...] = (
        "Real training requires external INPE PRODES annual clearing labels kept outside Git.",
        "Hansen GFC lossyear cutoff is 2024 and cannot confirm later conditions.",
        "Uncertain dates, prior losses, non-forest, water, and future features are excluded.",
        NO_LEGAL_INFERENCE_NOTICE,
    )


class ProdesSampleRecord(BaseModel):
    """Metadata and optional asset paths for one dated Brazil forest-loss sample."""

    sample_id: str = Field(min_length=1)
    region_id: str = Field(min_length=1)
    baseline_year: int = Field(ge=2000, le=2100)
    target_year: int = Field(ge=2001, le=2100)
    frame_a_date: str = Field(min_length=10)
    frame_b_date: str = Field(min_length=10)
    feature_dates: dict[str, str] = Field(default_factory=dict)
    target_cutoff_date: str | None = None
    date_uncertain: bool = False
    prodes_label_available: bool = False
    prodes_label_source: LabelSource = "unavailable"
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    pixel_size_m: float | None = 10.0
    before_rgb_path: str | None = None
    after_rgb_path: str | None = None
    before_bands_path: str | None = None
    after_bands_path: str | None = None
    baseline_forest_path: str | None = None
    prior_loss_path: str | None = None
    uncertain_mask_path: str | None = None
    prodes_label_path: str | None = None
    chip_sha256: str | None = None
    stac_id_a: str | None = None
    stac_id_b: str | None = None

    @field_validator("sample_id", "region_id")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be blank")
        return cleaned

    @model_validator(mode="after")
    def _validate_years(self) -> ProdesSampleRecord:
        if self.target_year <= self.baseline_year:
            raise ValueError(
                f"target_year ({self.target_year}) must exceed baseline_year ({self.baseline_year})"
            )
        if self.target_cutoff_date is None:
            self.target_cutoff_date = f"{self.target_year}-12-31"
        return self


class ExcludedSampleRecord(BaseModel):
    """Audit entry explaining why a candidate sample was excluded before sampling."""

    sample_id: str
    region_id: str
    reason: Literal[
        "date_uncertain",
        "invalid_chronology",
        "future_feature",
        "missing_external_prodes_labels",
        "zero_eligible_forest_pixels",
    ]
    detail: str


class ExclusionAudit(BaseModel):
    """Summary of all sample-level exclusions applied prior to region splitting."""

    total_candidates: int = Field(ge=0)
    retained_count: int = Field(ge=0)
    excluded_count: int = Field(ge=0)
    counts_by_reason: dict[str, int] = Field(default_factory=dict)
    excluded_samples: list[ExcludedSampleRecord] = Field(default_factory=list)


class ProdesHoldoutManifest(BaseModel):
    """Verified geographic-holdout split manifest separated by region before sampling."""

    model_track: str = PRODES_MODEL_TRACK
    isolated_from_forest_change_v1: Literal[True] = True
    isolated_from_v2_143_148: Literal[True] = True
    regions_separated_before_sampling: Literal[True] = True
    seed: int
    min_buffer_km: float = Field(ge=0.0)
    min_cross_split_km: float | None = Field(default=None, ge=0.0)
    external_prodes_labels_required: bool
    contains_synthetic_fixtures: bool = False
    regions: dict[SplitName, list[str]]
    samples: dict[SplitName, list[ProdesSampleRecord]]
    counts: dict[SplitName, int]
    exclusion_audit: ExclusionAudit
    attribution: ProdesSourceAttribution = Field(default_factory=ProdesSourceAttribution)
    no_legal_inference_notice: str = NO_LEGAL_INFERENCE_NOTICE


class ProdesAreaMetrics(BaseModel):
    """Held-out pixel accuracy and area-bias metrics within eligible baseline forest."""

    valid_pixels: int = Field(ge=0)
    excluded_pixels: int = Field(ge=0)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    iou: float = Field(ge=0.0, le=1.0)
    false_positive_rate: float = Field(ge=0.0, le=1.0)
    predicted_positive_pixels: int = Field(ge=0)
    reference_positive_pixels: int = Field(ge=0)
    area_bias_pixels: int
    relative_area_bias: float | None = None
    abs_relative_area_bias: float | None = None
    area_ratio: float | None = None
    pixel_size_m: float | None = None
    predicted_area_ha: float | None = None
    reference_area_ha: float | None = None
    area_bias_ha: float | None = None


class ProdesRegionalEvaluation(BaseModel):
    """Pooled and per-region held-out evaluation summary."""

    split: SplitName
    sample_count: int = Field(ge=0)
    region_count: int = Field(ge=0)
    pooled: ProdesAreaMetrics
    regions: dict[str, ProdesAreaMetrics]
    mean_region_f1: float = Field(ge=0.0, le=1.0)
    worst_region_f1: float = Field(ge=0.0, le=1.0)
    mean_region_iou: float = Field(ge=0.0, le=1.0)
    mean_abs_relative_area_bias: float | None = None


class ProdesPixelEligibilityResult(BaseModel):
    """Summary counts from combining baseline forest, prior-loss, and uncertain masks."""

    total_pixels: int = Field(ge=0)
    eligible_forest_pixels: int = Field(ge=0)
    excluded_non_forest_pixels: int = Field(ge=0)
    excluded_prior_loss_pixels: int = Field(ge=0)
    excluded_uncertain_pixels: int = Field(ge=0)
    clearing_in_forest_pixels: int = Field(ge=0)
    clearing_outside_forest_ignored_pixels: int = Field(ge=0)


def parse_iso_date(raw: str | None) -> date | None:
    """Parse an ISO YYYY-MM-DD (or YYYY-MM-DDTHH:MM:SS...) date string."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two WGS84 points."""
    radius_km = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(a)))


def assign_spatial_regions(
    records: Sequence[ProdesSampleRecord],
    *,
    block_deg: float = 0.5,
) -> list[ProdesSampleRecord]:
    """Assign deterministic geographic region IDs before sampling.

    Prefers the Sentinel-2 MGRS tile parsed from ``stac_id_a``/``stac_id_b`` when
    present; otherwise groups coordinates into ``block_deg`` x ``block_deg`` cells.
    """
    if block_deg <= 0:
        raise ValueError("block_deg must be positive")
    updated: list[ProdesSampleRecord] = []
    for rec in records:
        region = rec.region_id
        for stac in (rec.stac_id_a, rec.stac_id_b):
            if stac and "_" in stac:
                parts = stac.split("_")
                if len(parts) >= 2 and parts[1]:
                    region = parts[1].lstrip("T") if parts[1].startswith("T") else parts[1]
                    break
        else:
            if rec.latitude is not None and rec.longitude is not None:
                lat_bin = math.floor(rec.latitude / block_deg)
                lon_bin = math.floor(rec.longitude / block_deg)
                region = f"GEO_{lat_bin:+d}_{lon_bin:+d}"
        updated.append(rec.model_copy(update={"region_id": region}))
    return updated


def validate_sample_temporal_integrity(
    sample: ProdesSampleRecord,
    *,
    strict: bool = False,
) -> tuple[bool, str | None, str | None]:
    """Check date certainty, strict A < B chronology, and absence of future features.

    Returns ``(ok, reason, detail)``. If ``strict=True``, raises
    :class:`TemporalLeakageError` on invalid chronology or future feature dates.
    """
    if sample.date_uncertain:
        detail = f"Sample '{sample.sample_id}' marked date_uncertain=True"
        if strict:
            raise TemporalLeakageError(detail)
        return False, "date_uncertain", detail

    date_a = parse_iso_date(sample.frame_a_date)
    date_b = parse_iso_date(sample.frame_b_date)
    cutoff = parse_iso_date(sample.target_cutoff_date)
    if date_a is None or date_b is None or cutoff is None:
        detail = f"Sample '{sample.sample_id}' has missing or unparseable acquisition/cutoff dates"
        if strict:
            raise TemporalLeakageError(detail)
        return False, "date_uncertain", detail

    if date_a >= date_b:
        detail = (
            f"Sample '{sample.sample_id}' violates chronology: "
            f"frame_a_date ({date_a}) >= frame_b_date ({date_b})"
        )
        if strict:
            raise TemporalLeakageError(detail)
        return False, "invalid_chronology", detail

    dates_to_check: dict[str, date] = {"frame_a": date_a, "frame_b": date_b}
    for key, raw in sample.feature_dates.items():
        parsed = parse_iso_date(raw)
        if parsed is None:
            detail = f"Sample '{sample.sample_id}' has unparseable feature date '{key}={raw}'"
            if strict:
                raise TemporalLeakageError(detail)
            return False, "date_uncertain", detail
        dates_to_check[key] = parsed

    future = {k: v.isoformat() for k, v in dates_to_check.items() if v > cutoff}
    if future:
        detail = (
            f"Sample '{sample.sample_id}' includes future feature(s) after "
            f"cutoff {cutoff.isoformat()}: {future}"
        )
        if strict:
            raise TemporalLeakageError(detail)
        return False, "future_feature", detail

    return True, None, None


def compute_prodes_eligible_masks(
    *,
    prodes_clearing_mask: np.ndarray,
    baseline_forest_mask: np.ndarray | None = None,
    prior_loss_mask: np.ndarray | None = None,
    uncertain_mask: np.ndarray | None = None,
    scl: np.ndarray | None = None,
    treecover_pct: np.ndarray | None = None,
    hansen_lossyear: np.ndarray | None = None,
    prodes_prior_clearing: np.ndarray | None = None,
    baseline_year: int = 2023,
    canopy_threshold_pct: int = MIN_CANOPY_PCT,
    case_id: str = "prodes_sample",
) -> tuple[np.ndarray, np.ndarray, ProdesPixelEligibilityResult]:
    """Restrict PRODES clearing labels to eligible baseline forest pixels.

    Excludes non-forest cover, prior losses (before ``baseline_year``), water,
    clouds/shadows/nodata (via ``scl``), and any per-pixel ``uncertain_mask``.
    """
    clearing = np.asarray(prodes_clearing_mask, dtype=bool)
    if clearing.ndim != 2 or clearing.size == 0:
        raise ProdesHoldoutError("prodes_clearing_mask must be a non-empty 2D array")
    shape = clearing.shape

    if treecover_pct is not None and hansen_lossyear is not None:
        scl_arr = (
            np.asarray(scl)
            if scl is not None
            else np.full(shape, 4, dtype=np.uint8)
        )
        hansen_eligible, exclusions, _ = build_forest_baseline_mask(
            case_id=case_id,
            baseline_year=baseline_year,
            treecover_pct=np.asarray(treecover_pct),
            hansen_lossyear=np.asarray(hansen_lossyear),
            scl=scl_arr,
            prodes_prior_clearing=prodes_prior_clearing,
            canopy_threshold_pct=canopy_threshold_pct,
        )
        base_forest = hansen_eligible | exclusions["prior_clearing"]
        combined_prior = exclusions["prior_clearing"]
        non_forest = exclusions["non_forest"] | exclusions["water"]
        uncertain_from_base = exclusions["unknown_reference"]
    else:
        if baseline_forest_mask is None:
            raise ProdesHoldoutError(
                "Provide either baseline_forest_mask or (treecover_pct, hansen_lossyear)"
            )
        base_forest = np.asarray(baseline_forest_mask, dtype=bool)
        if base_forest.shape != shape:
            raise ProdesHoldoutError("baseline_forest_mask shape must match clearing mask")
        non_forest = ~base_forest
        combined_prior = np.zeros(shape, dtype=bool)
        uncertain_from_base = np.zeros(shape, dtype=bool)
        if scl is not None:
            scl_arr = np.asarray(scl)
            if scl_arr.shape != shape:
                raise ProdesHoldoutError("scl shape must match clearing mask")
            usable_scl, _ = classify(scl_arr)
            water = scl_arr == 6
            non_forest = non_forest | water
            uncertain_from_base = uncertain_from_base | (~usable_scl & ~water)

    if prior_loss_mask is not None:
        prior_arr = np.asarray(prior_loss_mask, dtype=bool)
        if prior_arr.shape != shape:
            raise ProdesHoldoutError("prior_loss_mask shape must match clearing mask")
        combined_prior = combined_prior | prior_arr
    if prodes_prior_clearing is not None:
        prodes_prior_arr = np.asarray(prodes_prior_clearing, dtype=bool)
        if prodes_prior_arr.shape != shape:
            raise ProdesHoldoutError("prodes_prior_clearing shape must match clearing mask")
        combined_prior = combined_prior | prodes_prior_arr

    if uncertain_mask is not None:
        unc_arr = np.asarray(uncertain_mask, dtype=bool)
        if unc_arr.shape != shape:
            raise ProdesHoldoutError("uncertain_mask shape must match clearing mask")
        combined_uncertain = uncertain_from_base | unc_arr
    else:
        combined_uncertain = uncertain_from_base

    eligible_mask = base_forest & ~non_forest & ~combined_prior & ~combined_uncertain
    target_clearing_mask = clearing & eligible_mask

    summary = ProdesPixelEligibilityResult(
        total_pixels=int(clearing.size),
        eligible_forest_pixels=int(eligible_mask.sum()),
        excluded_non_forest_pixels=int(non_forest.sum()),
        excluded_prior_loss_pixels=int(combined_prior.sum()),
        excluded_uncertain_pixels=int(combined_uncertain.sum()),
        clearing_in_forest_pixels=int(target_clearing_mask.sum()),
        clearing_outside_forest_ignored_pixels=int((clearing & ~eligible_mask).sum()),
    )
    return eligible_mask, target_clearing_mask, summary


def filter_eligible_prodes_samples(
    records: Sequence[ProdesSampleRecord],
    *,
    require_external_labels: bool = True,
    allow_synthetic_fixture: bool = False,
) -> tuple[list[ProdesSampleRecord], ExclusionAudit]:
    """Exclude uncertain dates, future features, bad chronology, and missing PRODES labels."""
    retained: list[ProdesSampleRecord] = []
    excluded: list[ExcludedSampleRecord] = []
    reason_counts: dict[str, int] = defaultdict(int)

    for rec in records:
        ok, reason, detail = validate_sample_temporal_integrity(rec, strict=False)
        if not ok:
            assert reason is not None and detail is not None
            reason_counts[reason] += 1
            excluded.append(
                ExcludedSampleRecord(
                    sample_id=rec.sample_id,
                    region_id=rec.region_id,
                    reason=reason,  # type: ignore[arg-type]
                    detail=detail,
                )
            )
            continue

        has_valid_label = rec.prodes_label_available and (
            rec.prodes_label_source == "external_inpe_prodes"
            or (allow_synthetic_fixture and rec.prodes_label_source == "synthetic_smoke_fixture")
        )
        if require_external_labels and not has_valid_label:
            reason_counts["missing_external_prodes_labels"] += 1
            excluded.append(
                ExcludedSampleRecord(
                    sample_id=rec.sample_id,
                    region_id=rec.region_id,
                    reason="missing_external_prodes_labels",
                    detail=(
                        f"Sample '{rec.sample_id}' lacks verified external INPE PRODES "
                        f"labels (source={rec.prodes_label_source})"
                    ),
                )
            )
            continue

        retained.append(rec)

    audit = ExclusionAudit(
        total_candidates=len(records),
        retained_count=len(retained),
        excluded_count=len(excluded),
        counts_by_reason=dict(sorted(reason_counts.items())),
        excluded_samples=excluded,
    )
    return retained, audit


def _min_cross_split_distance_km(
    samples_by_split: dict[SplitName, list[ProdesSampleRecord]],
) -> float | None:
    splits = ("train", "val", "test")
    min_dist: float | None = None
    for idx, split_a in enumerate(splits):
        pts_a = [
            (s.latitude, s.longitude)
            for s in samples_by_split[split_a]
            if s.latitude is not None and s.longitude is not None
        ]
        if not pts_a:
            continue
        for split_b in splits[idx + 1 :]:
            pts_b = [
                (s.latitude, s.longitude)
                for s in samples_by_split[split_b]
                if s.latitude is not None and s.longitude is not None
            ]
            for lat1, lon1 in pts_a:
                for lat2, lon2 in pts_b:
                    dist = haversine_km(lat1, lon1, lat2, lon2)
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
    return round(min_dist, 3) if min_dist is not None else None


def verify_geographic_holdout_integrity(manifest: ProdesHoldoutManifest) -> None:
    """Verify strict region separation, sample uniqueness, hash isolation, and chronology."""
    seen_regions: dict[str, SplitName] = {}
    seen_samples: dict[str, SplitName] = {}
    seen_hashes: dict[str, tuple[SplitName, str]] = {}

    for split in ("train", "val", "test"):
        declared_regions = set(manifest.regions[split])
        for sample in manifest.samples[split]:
            if sample.region_id not in declared_regions:
                raise ProdesHoldoutError(
                    f"Sample '{sample.sample_id}' region '{sample.region_id}' not in {split} regions"
                )
            prior_region = seen_regions.get(sample.region_id)
            if prior_region is not None and prior_region != split:
                raise ProdesHoldoutError(
                    f"Geographic region '{sample.region_id}' leaks across {prior_region} and {split}"
                )
            seen_regions[sample.region_id] = split

            prior_sample = seen_samples.get(sample.sample_id)
            if prior_sample is not None:
                raise ProdesHoldoutError(
                    f"Sample '{sample.sample_id}' duplicated across splits ({prior_sample}, {split})"
                )
            seen_samples[sample.sample_id] = split

            validate_sample_temporal_integrity(sample, strict=True)

            if sample.chip_sha256:
                prior_hash = seen_hashes.get(sample.chip_sha256)
                if prior_hash is not None and prior_hash[0] != split:
                    raise ProdesHoldoutError(
                        f"Chip hash {sample.chip_sha256[:12]} leaks across {prior_hash[0]} and {split}"
                    )
                seen_hashes[sample.chip_sha256] = (split, sample.sample_id)

        for region in declared_regions:
            prior_region = seen_regions.get(region)
            if prior_region is not None and prior_region != split:
                raise ProdesHoldoutError(
                    f"Declared region '{region}' leaks across {prior_region} and {split}"
                )
            seen_regions[region] = split

    if manifest.min_buffer_km > 0 and manifest.min_cross_split_km is not None:
        if manifest.min_cross_split_km < manifest.min_buffer_km:
            raise ProdesHoldoutError(
                f"Cross-split spatial distance ({manifest.min_cross_split_km:.2f} km) "
                f"violates required buffer ({manifest.min_buffer_km:.2f} km)"
            )


def split_prodes_regions(
    records: Sequence[ProdesSampleRecord],
    *,
    train_fraction: float = 0.6,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 42,
    require_external_labels: bool = True,
    allow_synthetic_fixture: bool = False,
    min_buffer_km: float = 0.0,
    explicit_splits: dict[str, SplitName] | None = None,
) -> ProdesHoldoutManifest:
    """Group samples by geographic region BEFORE sampling and partition into train/val/test."""
    if not math.isclose(train_fraction + val_fraction + test_fraction, 1.0, rel_tol=1e-6):
        raise ProdesHoldoutError("train_fraction + val_fraction + test_fraction must equal 1.0")
    if min(train_fraction, val_fraction, test_fraction) <= 0.0:
        raise ProdesHoldoutError("Split fractions must all be positive")

    retained, audit = filter_eligible_prodes_samples(
        records,
        require_external_labels=require_external_labels,
        allow_synthetic_fixture=allow_synthetic_fixture,
    )
    if not retained:
        if require_external_labels and audit.counts_by_reason.get("missing_external_prodes_labels", 0) > 0:
            raise ExternalProdesLabelsRequiredError(EXTERNAL_PRODES_REQUIRED_MSG)
        raise ProdesHoldoutError("No eligible PRODES samples remain after exclusions")

    by_region: dict[str, list[ProdesSampleRecord]] = defaultdict(list)
    for rec in retained:
        by_region[rec.region_id].append(rec)

    region_ids = sorted(by_region)
    if len(region_ids) < 3 and explicit_splits is None:
        raise ProdesHoldoutError(
            f"Geographic holdout requires at least 3 distinct regions for train/val/test, got {len(region_ids)}"
        )

    region_split: dict[str, SplitName] = {}
    if explicit_splits is not None:
        for region_id in region_ids:
            if region_id not in explicit_splits:
                raise ProdesHoldoutError(f"Region '{region_id}' missing from explicit_splits")
            region_split[region_id] = explicit_splits[region_id]
    else:
        rng = random.Random(seed)
        shuffled = list(region_ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, round(n * val_fraction))
        n_test = max(1, round(n * test_fraction))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ProdesHoldoutError("Insufficient regions to populate non-empty train/val/test splits")
        for r in shuffled[:n_train]:
            region_split[r] = "train"
        for r in shuffled[n_train : n_train + n_val]:
            region_split[r] = "val"
        for r in shuffled[n_train + n_val :]:
            region_split[r] = "test"

    regions_by_split: dict[SplitName, list[str]] = {"train": [], "val": [], "test": []}
    samples_by_split: dict[SplitName, list[ProdesSampleRecord]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for region_id in region_ids:
        target_split = region_split[region_id]
        regions_by_split[target_split].append(region_id)
        samples_by_split[target_split].extend(by_region[region_id])

    for split in ("train", "val", "test"):
        if not regions_by_split[split] or not samples_by_split[split]:
            raise ProdesHoldoutError(f"Geographic split '{split}' must not be empty")

    min_cross_km = _min_cross_split_distance_km(samples_by_split)
    contains_synth = any(
        s.prodes_label_source == "synthetic_smoke_fixture" for s in retained
    )

    manifest = ProdesHoldoutManifest(
        seed=seed,
        min_buffer_km=min_buffer_km,
        min_cross_split_km=min_cross_km,
        external_prodes_labels_required=require_external_labels,
        contains_synthetic_fixtures=contains_synth,
        regions=regions_by_split,
        samples=samples_by_split,
        counts={k: len(v) for k, v in samples_by_split.items()},
        exclusion_audit=audit,
    )
    verify_geographic_holdout_integrity(manifest)
    return manifest


def _area_metrics_from_counts(
    *,
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    excluded_pixels: int,
    pixel_size_m: float | None,
) -> ProdesAreaMetrics:
    base: BinaryChangeMetrics = metrics_from_counts(tp, fp, tn, fn)
    valid_pixels = tp + fp + tn + fn
    pred_pos = tp + fp
    ref_pos = tp + fn
    bias_px = pred_pos - ref_pos

    if ref_pos > 0:
        rel_bias = round(bias_px / ref_pos, 6)
        abs_rel_bias = round(abs(bias_px) / ref_pos, 6)
        area_ratio = round(pred_pos / ref_pos, 6)
    else:
        rel_bias = None
        abs_rel_bias = None
        area_ratio = None

    reliable_scale = (
        pixel_size_m is not None and math.isfinite(pixel_size_m) and pixel_size_m > 0
    )
    if reliable_scale:
        assert pixel_size_m is not None
        ha_per_px = (pixel_size_m**2) / 10_000.0
        pred_ha = round(pred_pos * ha_per_px, 4)
        ref_ha = round(ref_pos * ha_per_px, 4)
        bias_ha = round(bias_px * ha_per_px, 4)
        out_px_m: float | None = float(pixel_size_m)
    else:
        pred_ha = None
        ref_ha = None
        bias_ha = None
        out_px_m = None

    return ProdesAreaMetrics(
        valid_pixels=valid_pixels,
        excluded_pixels=excluded_pixels,
        tp=base.tp,
        fp=base.fp,
        tn=base.tn,
        fn=base.fn,
        precision=base.precision,
        recall=base.recall,
        f1=base.f1,
        iou=base.iou,
        false_positive_rate=base.false_positive_rate,
        predicted_positive_pixels=pred_pos,
        reference_positive_pixels=ref_pos,
        area_bias_pixels=bias_px,
        relative_area_bias=rel_bias,
        abs_relative_area_bias=abs_rel_bias,
        area_ratio=area_ratio,
        pixel_size_m=out_px_m,
        predicted_area_ha=pred_ha,
        reference_area_ha=ref_ha,
        area_bias_ha=bias_ha,
    )


def compute_prodes_metrics(
    prediction_mask: np.ndarray,
    target_clearing_mask: np.ndarray,
    valid_forest_mask: np.ndarray,
    *,
    pixel_size_m: float | None = 10.0,
) -> ProdesAreaMetrics:
    """Compute held-out precision, recall, F1, IoU, and area bias inside baseline forest."""
    pred = np.asarray(prediction_mask, dtype=bool)
    tgt = np.asarray(target_clearing_mask, dtype=bool)
    valid = np.asarray(valid_forest_mask, dtype=bool)
    if pred.shape != tgt.shape or pred.shape != valid.shape or pred.ndim != 2 or not pred.size:
        raise ProdesHoldoutError("prediction, target, and valid masks must share 2D shape")

    p_val = pred[valid]
    t_val = tgt[valid]
    tp = int(np.count_nonzero(p_val & t_val))
    fp = int(np.count_nonzero(p_val & ~t_val))
    tn = int(np.count_nonzero(~p_val & ~t_val))
    fn = int(np.count_nonzero(~p_val & t_val))
    excluded = int(valid.size - valid.sum())
    return _area_metrics_from_counts(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        excluded_pixels=excluded,
        pixel_size_m=pixel_size_m,
    )


def aggregate_prodes_regional_metrics(
    sample_counts: Sequence[tuple[str, int, int, int, int, int]],
    *,
    split: SplitName,
    pixel_size_m: float | None = 10.0,
) -> ProdesRegionalEvaluation:
    """Aggregate ``(region_id, tp, fp, tn, fn, excluded_pixels)`` into pooled & regional metrics."""
    if not sample_counts:
        raise ProdesHoldoutError("Cannot aggregate empty evaluation counts")

    by_region: dict[str, list[int]] = {}
    for region_id, tp, fp, tn, fn, exc in sample_counts:
        acc = by_region.setdefault(region_id, [0, 0, 0, 0, 0])
        acc[0] += int(tp)
        acc[1] += int(fp)
        acc[2] += int(tn)
        acc[3] += int(fn)
        acc[4] += int(exc)

    regions: dict[str, ProdesAreaMetrics] = {}
    totals = [0, 0, 0, 0, 0]
    for region_id in sorted(by_region):
        vals = by_region[region_id]
        for idx in range(5):
            totals[idx] += vals[idx]
        regions[region_id] = _area_metrics_from_counts(
            tp=vals[0],
            fp=vals[1],
            tn=vals[2],
            fn=vals[3],
            excluded_pixels=vals[4],
            pixel_size_m=pixel_size_m,
        )

    pooled = _area_metrics_from_counts(
        tp=totals[0],
        fp=totals[1],
        tn=totals[2],
        fn=totals[3],
        excluded_pixels=totals[4],
        pixel_size_m=pixel_size_m,
    )
    f1s = [m.f1 for m in regions.values()]
    ious = [m.iou for m in regions.values()]
    abs_biases = [
        m.abs_relative_area_bias
        for m in regions.values()
        if m.abs_relative_area_bias is not None
    ]
    return ProdesRegionalEvaluation(
        split=split,
        sample_count=len(sample_counts),
        region_count=len(regions),
        pooled=pooled,
        regions=regions,
        mean_region_f1=round(sum(f1s) / len(f1s), 6),
        worst_region_f1=round(min(f1s), 6),
        mean_region_iou=round(sum(ious) / len(ious), 6),
        mean_abs_relative_area_bias=(
            round(sum(abs_biases) / len(abs_biases), 6) if abs_biases else None
        ),
    )


def audit_brazil_catalogue_prodes_readiness(
    *,
    primary_path: Path = PRIMARY_SITES_PATH,
    additional_path: Path = ADDITIONAL_SITES_PATH,
    external_prodes_dir: Path | None = None,
    target_year: int = 2024,
) -> dict[str, Any]:
    """Audit the 102 indexed Brazilian sites for geographic region grouping and PRODES readiness.

    Verifies that external INPE PRODES annual clearing labels are required for
    real training and reports ``external_prodes_labels_present=False`` when none
    exist in ``external_prodes_dir``.
    """
    sites: dict[str, dict[str, Any]] = {}
    if primary_path.is_file():
        sites.update(json.loads(primary_path.read_text(encoding="utf-8")))
    if additional_path.is_file():
        sites.update(json.loads(additional_path.read_text(encoding="utf-8")))

    records: list[ProdesSampleRecord] = []
    for site_id, meta in sorted(sites.items()):
        frames = meta.get("frames", [])
        if len(frames) < 2:
            continue
        frame_a = frames[0]
        frame_b = frames[1]
        a_date = str(frame_a.get("acquired", ""))
        b_date = str(frame_b.get("acquired", ""))
        b_year = int(b_date[:4]) if len(b_date) >= 4 and b_date[:4].isdigit() else target_year
        a_year = int(a_date[:4]) if len(a_date) >= 4 and a_date[:4].isdigit() else (b_year - 1)
        if b_year <= a_year:
            b_year = a_year + 1

        prodes_present = False
        prodes_path: str | None = None
        if external_prodes_dir is not None:
            candidate = external_prodes_dir / f"{site_id}_prodes_{b_year}.tif"
            if not candidate.is_file():
                candidate = external_prodes_dir / f"{site_id}_prodes.png"
            if candidate.is_file():
                prodes_present = True
                prodes_path = str(candidate)

        records.append(
            ProdesSampleRecord(
                sample_id=site_id,
                region_id=site_id,
                baseline_year=a_year,
                target_year=b_year,
                frame_a_date=a_date,
                frame_b_date=b_date,
                feature_dates={
                    "frame_a": a_date,
                    "frame_b": b_date,
                },
                target_cutoff_date=f"{b_year}-12-31",
                date_uncertain=not (parse_iso_date(a_date) and parse_iso_date(b_date)),
                prodes_label_available=prodes_present,
                prodes_label_source=(
                    "external_inpe_prodes" if prodes_present else "unavailable"
                ),
                latitude=meta.get("latitude"),
                longitude=meta.get("longitude"),
                pixel_size_m=10.0,
                prodes_label_path=prodes_path,
                stac_id_a=frame_a.get("stac_id"),
                stac_id_b=frame_b.get("stac_id"),
            )
        )

    regionalized = assign_spatial_regions(records)
    # Build preview holdout without requiring external labels just to verify region grouping.
    preview_manifest = split_prodes_regions(
        regionalized,
        require_external_labels=False,
        seed=42,
    )
    labeled_count = sum(1 for r in regionalized if r.prodes_label_available)
    return {
        "model_track": PRODES_MODEL_TRACK,
        "isolated_from_forest_change_v1": True,
        "isolated_from_v2_143_148": True,
        "total_indexed_sites": len(regionalized),
        "total_regions": sum(len(v) for v in preview_manifest.regions.values()),
        "preview_region_splits": preview_manifest.regions,
        "preview_sample_counts": preview_manifest.counts,
        "min_cross_split_km": preview_manifest.min_cross_split_km,
        "external_prodes_labels_present": labeled_count > 0,
        "external_prodes_labeled_sites": labeled_count,
        "ready_for_real_prodes_training": labeled_count == len(regionalized) and labeled_count > 0,
        "required_action_for_real_training": EXTERNAL_PRODES_REQUIRED_MSG,
        "rgb_fallback_available": True,
        "no_legal_inference_notice": NO_LEGAL_INFERENCE_NOTICE,
    }
