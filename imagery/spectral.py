"""Aligned red, NIR, SWIR2, and SCL spectral index and 102-site gap auditing.

Implements multi-date registration validation, NDVI and NBR computation with
explicit nodata, cloud/shadow, and zero-denominator exclusion, plus catalogue-wide
source-gap reporting across the 102-site index.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rasterio

from .align import grid_of
from .previews import classify

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SITES_PATH = REPO_ROOT / "frontend" / "src" / "sites.json"
ADDITIONAL_SITES_PATH = REPO_ROOT / "frontend" / "src" / "additional.json"

REQUIRED_OPTICAL_BANDS = ("red", "nir", "swir2", "scl")
MISSING_VALUE = -9999.0


@dataclass(frozen=True)
class FrameSpectralSummary:
    """Valid-pixel and spectral summary for a single aligned observation date."""

    role: str
    acquired: str
    stac_id: str | None
    total_pixels: int
    usable_pixels: int
    cloud_pixels: int
    shadow_or_nodata_pixels: int
    ndvi_valid_pixels: int
    nbr_valid_pixels: int
    ndvi_mean: float | None
    nbr_mean: float | None
    missing_bands: tuple[str, ...]


@dataclass(frozen=True)
class MultiDateSpectralResult:
    """Three-date A/B/C NDVI, NBR, joint validity, and per-date gap report."""

    case_id: str
    grid: dict
    joint_usable_pixels: int
    joint_usable_fraction: float
    frames: tuple[FrameSpectralSummary, ...]
    source_gaps_by_date: dict[str, list[str]]
    ndvi_by_role: dict[str, np.ndarray]
    nbr_by_role: dict[str, np.ndarray]
    joint_valid_mask: np.ndarray


def normalized_difference(
    band_a: np.ndarray,
    band_b: np.ndarray,
    scl: np.ndarray,
    *,
    nodata_a: float | None = 0.0,
    nodata_b: float | None = 0.0,
    scale_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (band_a - band_b) / (band_a + band_b), excluding clouds, shadows, nodata, and zero sums."""
    arr_a = np.asarray(band_a, dtype=np.float64)
    arr_b = np.asarray(band_b, dtype=np.float64)
    scl_arr = np.asarray(scl)
    if arr_a.shape != arr_b.shape or arr_a.shape != scl_arr.shape:
        raise ValueError("Spectral bands and SCL must share identical dimensions")
    if arr_a.ndim != 2 or arr_a.size == 0:
        raise ValueError("Expected non-empty 2D raster arrays")

    usable_scl, _ = classify(scl_arr)
    finite_a = np.isfinite(arr_a) & (arr_a != MISSING_VALUE)
    finite_b = np.isfinite(arr_b) & (arr_b != MISSING_VALUE)
    if nodata_a is not None:
        finite_a &= arr_a != nodata_a
    if nodata_b is not None:
        finite_b &= arr_b != nodata_b

    corr_a = arr_a + scale_offset
    corr_b = arr_b + scale_offset
    positive = finite_a & finite_b & (corr_a > 0.0) & (corr_b > 0.0)
    denom = corr_a + corr_b
    valid = usable_scl & positive & (denom > 0.0)

    out = np.full(arr_a.shape, np.nan, dtype=np.float64)
    out[valid] = (corr_a[valid] - corr_b[valid]) / denom[valid]
    return out, valid


def compute_ndvi_and_nbr(
    *,
    red: np.ndarray,
    nir: np.ndarray,
    swir2: np.ndarray,
    scl: np.ndarray,
    scale_offset: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute NDVI and NBR arrays alongside validity masks for one date."""
    usable, cloud = classify(np.asarray(scl))
    ndvi_arr, ndvi_valid = normalized_difference(nir, red, scl, scale_offset=scale_offset)
    nbr_arr, nbr_valid = normalized_difference(nir, swir2, scl, scale_offset=scale_offset)
    shadow_or_nodata = ~usable & ~cloud
    return {
        "ndvi": ndvi_arr,
        "nbr": nbr_arr,
        "usable": usable,
        "cloud": cloud,
        "shadow_or_nodata": shadow_or_nodata,
        "ndvi_valid": ndvi_valid,
        "nbr_valid": nbr_valid,
    }


def _normalize_grid(grid: dict) -> dict:
    return {
        "crs": str(grid["crs"]),
        "size": [int(grid["size"][0]), int(grid["size"][1])],
        "transform": [float(v) for v in grid["transform"][:6]],
        "pixel_size_m": float(grid.get("pixel_size_m", 10)),
    }


def _read_aligned_band(path: Path, expected_grid: dict, *, is_scl: bool = False) -> np.ndarray:
    with rasterio.open(path) as src:
        if _normalize_grid(grid_of(src)) != _normalize_grid(expected_grid):
            raise ValueError(f"Grid registration mismatch for {path}")
        if is_scl and src.dtypes[0] != "uint8":
            raise ValueError(f"Expected uint8 SCL dtype for {path}")
        band = src.read(1, masked=True)
        fill = 0 if is_scl else np.nan
        return band.astype("float64" if not is_scl else "uint8").filled(fill)


def align_and_compute_case_spectra(
    *,
    case_id: str,
    frames: list[dict],
    base_dir: Path,
    scale_offset: float = 0.0,
) -> MultiDateSpectralResult:
    """Validate A/B/C grid alignment, compute NDVI/NBR/joint validity, and report per-date gaps."""
    if [f.get("role") for f in frames] != ["A", "B", "C"]:
        raise ValueError("Expected ordered frames A, B, C")
    dates = [str(f["acquired"]) for f in frames]
    if not dates[0] < dates[1] < dates[2]:
        raise ValueError("Frames must satisfy strict chronology A < B < C")

    ref_grid = frames[0]["grid"]
    ndvi_by_role: dict[str, np.ndarray] = {}
    nbr_by_role: dict[str, np.ndarray] = {}
    joint_valid: np.ndarray | None = None
    summaries: list[FrameSpectralSummary] = []
    source_gaps: dict[str, list[str]] = {}

    for frame in frames:
        role = str(frame["role"])
        acquired = str(frame["acquired"])
        if frame.get("grid") != ref_grid:
            raise ValueError(f"Frame {role} grid disagrees with baseline frame A")

        missing: list[str] = []
        arrays: dict[str, np.ndarray] = {}
        for band_key in REQUIRED_OPTICAL_BANDS:
            rel = frame.get(band_key)
            if not rel:
                missing.append(band_key)
                continue
            path = (base_dir / str(rel)).resolve()
            if not path.is_relative_to(base_dir.resolve()) or not path.is_file():
                missing.append(band_key)
                continue
            arrays[band_key] = _read_aligned_band(path, ref_grid, is_scl=(band_key == "scl"))

        source_gaps[acquired] = list(missing)
        total = int(ref_grid["size"][0]) * int(ref_grid["size"][1])

        if missing:
            summaries.append(
                FrameSpectralSummary(
                    role=role,
                    acquired=acquired,
                    stac_id=frame.get("stac_id"),
                    total_pixels=total,
                    usable_pixels=0,
                    cloud_pixels=0,
                    shadow_or_nodata_pixels=total,
                    ndvi_valid_pixels=0,
                    nbr_valid_pixels=0,
                    ndvi_mean=None,
                    nbr_mean=None,
                    missing_bands=tuple(missing),
                )
            )
            joint_valid = np.zeros((ref_grid["size"][1], ref_grid["size"][0]), dtype=bool)
            continue

        metrics = compute_ndvi_and_nbr(
            red=arrays["red"],
            nir=arrays["nir"],
            swir2=arrays["swir2"],
            scl=arrays["scl"],
            scale_offset=scale_offset,
        )
        ndvi_by_role[role] = metrics["ndvi"]
        nbr_by_role[role] = metrics["nbr"]
        both_indices_valid = metrics["ndvi_valid"] & metrics["nbr_valid"]
        joint_valid = (
            both_indices_valid if joint_valid is None else (joint_valid & both_indices_valid)
        )
        summaries.append(
            FrameSpectralSummary(
                role=role,
                acquired=acquired,
                stac_id=frame.get("stac_id"),
                total_pixels=total,
                usable_pixels=int(metrics["usable"].sum()),
                cloud_pixels=int(metrics["cloud"].sum()),
                shadow_or_nodata_pixels=int(metrics["shadow_or_nodata"].sum()),
                ndvi_valid_pixels=int(metrics["ndvi_valid"].sum()),
                nbr_valid_pixels=int(metrics["nbr_valid"].sum()),
                ndvi_mean=(
                    round(float(np.nanmean(metrics["ndvi"])), 6)
                    if metrics["ndvi_valid"].any()
                    else None
                ),
                nbr_mean=(
                    round(float(np.nanmean(metrics["nbr"])), 6)
                    if metrics["nbr_valid"].any()
                    else None
                ),
                missing_bands=(),
            )
        )

    assert joint_valid is not None
    total_pixels = int(joint_valid.size)
    joint_count = int(joint_valid.sum())
    return MultiDateSpectralResult(
        case_id=case_id,
        grid=ref_grid,
        joint_usable_pixels=joint_count,
        joint_usable_fraction=joint_count / total_pixels if total_pixels else 0.0,
        frames=tuple(summaries),
        source_gaps_by_date=source_gaps,
        ndvi_by_role=ndvi_by_role,
        nbr_by_role=nbr_by_role,
        joint_valid_mask=joint_valid,
    )


def audit_catalogue_spectral_gaps(
    *,
    evidence_dir: Path | None = None,
    primary_path: Path = PRIMARY_SITES_PATH,
    additional_path: Path = ADDITIONAL_SITES_PATH,
) -> dict:
    """Audit all 102 indexed sites for dated scene alignment and SWIR2/NBR source availability."""
    sites: dict[str, dict] = {}
    if primary_path.is_file():
        sites.update(json.loads(primary_path.read_text(encoding="utf-8")))
    if additional_path.is_file():
        sites.update(json.loads(additional_path.read_text(encoding="utf-8")))

    site_reports: dict[str, dict] = {}
    complete_optical_sites = 0
    for site_id, meta in sorted(sites.items()):
        frames = meta.get("frames", [])
        role_gaps: dict[str, list[str]] = {}
        for frame in frames:
            date_key = str(frame.get("acquired", frame.get("role")))
            missing: list[str] = []
            if not frame.get("stac_id"):
                missing.append("stac_id")
            if evidence_dir is not None:
                site_folder = evidence_dir / site_id
                prefix = f"{frame['role']}-{frame['acquired']}"
                if not (site_folder / f"{prefix}.png").is_file():
                    missing.append("rgb")
                if not (site_folder / f"{prefix}_swir2.tif").is_file():
                    missing.append("swir2")
            else:
                missing.append("swir2_unverified")
            role_gaps[date_key] = missing
        has_all_bands = all(not gaps for gaps in role_gaps.values())
        if has_all_bands:
            complete_optical_sites += 1
        site_reports[site_id] = {
            "chronology_ok": len(frames) == 3
            and frames[0]["acquired"] < frames[1]["acquired"] < frames[2]["acquired"],
            "gaps_by_date": role_gaps,
        }

    return {
        "total_sites": len(sites),
        "complete_spectral_sites": complete_optical_sites,
        "sites_with_source_gaps": len(sites) - complete_optical_sites,
        "sites": site_reports,
    }


def export_spectral_summary(result: MultiDateSpectralResult) -> dict:
    """Serialize MultiDateSpectralResult metadata without raw numpy arrays."""
    return {
        "case_id": result.case_id,
        "grid": result.grid,
        "joint_usable_pixels": result.joint_usable_pixels,
        "joint_usable_fraction": round(result.joint_usable_fraction, 6),
        "source_gaps_by_date": result.source_gaps_by_date,
        "frames": [asdict(item) for item in result.frames],
    }
