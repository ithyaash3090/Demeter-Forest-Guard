"""Map alert cluster footprints to model inference bounding boxes and patch grid coords.

This module connects spatial-temporal DBSCAN alert clusters
(``backend.clustering.AlertCluster``) to north-up UTM raster grids matching
``imagery/contract.py`` and ``backend/validation.py``, producing deterministic
pixel-space inference bounding boxes and patch grid coordinates without
requiring heavy geospatial runtime dependencies.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.clustering import AlertCluster

# WGS84 ellipsoid constants for pure-Python Transverse Mercator (UTM) projection.
_WGS84_A = 6_378_137.0
_WGS84_F = 1.0 / 298.257_223_563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_EP2 = _WGS84_E2 / (1.0 - _WGS84_E2)
_UTM_K0 = 0.9996
_UTM_CRS_RE = re.compile(r"^EPSG:32(?P<hemi>[67])(?P<zone>0[1-9]|[1-5][0-9]|60)$")


class RasterGridSpec(BaseModel):
    """North-up projected raster grid metadata aligned with imagery/contract.py."""

    model_config = ConfigDict(frozen=True)

    crs: str = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    transform: tuple[float, float, float, float, float, float]
    pixel_size_m: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_north_up_transform(self) -> RasterGridSpec:
        a, b, x0, d, e, y0 = self.transform
        if not all(math.isfinite(v) for v in (a, b, x0, d, e, y0)):
            raise ValueError("Affine transform values must be finite")
        if b != 0 or d != 0:
            raise ValueError(
                f"Only north-up unrotated grids are supported, got b={b}, d={d}"
            )
        if a <= 0 or e >= 0:
            raise ValueError(
                f"Expected north-up pixel scale with a > 0 and e < 0, got a={a}, e={e}"
            )
        return self

    @classmethod
    def from_frame_grid(cls, grid: dict) -> RasterGridSpec:
        """Construct a RasterGridSpec from a frame ``grid`` metadata dictionary."""
        size = grid["size"]
        if len(size) != 2:
            raise ValueError(f"Expected 2-element grid size, got {size}")
        transform = tuple(float(v) for v in grid["transform"])
        if len(transform) != 6:
            raise ValueError(f"Expected 6-element affine transform, got {transform}")
        pixel_size_m = float(grid.get("pixel_size_m", abs(transform[0])))
        return cls(
            crs=str(grid["crs"]),
            width=int(size[0]),
            height=int(size[1]),
            transform=transform,  # type: ignore[arg-type]
            pixel_size_m=pixel_size_m,
        )

    def to_crs_bounds(self) -> tuple[float, float, float, float]:
        """Return ``(min_x, min_y, max_x, max_y)`` in the grid CRS."""
        a, _, x0, _, e, y0 = self.transform
        min_x = x0
        max_x = x0 + (self.width * a)
        max_y = y0
        min_y = y0 + (self.height * e)
        return (min_x, min_y, max_x, max_y)

    def projected_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Convert projected CRS coordinates ``(x, y)`` to fractional ``(col, row)``."""
        a, _, x0, _, e, y0 = self.transform
        col = (x - x0) / a
        row = (y - y0) / e
        return (col, row)

    def pixel_to_projected(self, col: float, row: float) -> tuple[float, float]:
        """Convert fractional ``(col, row)`` pixel coordinates to projected ``(x, y)``."""
        a, _, x0, _, e, y0 = self.transform
        x = x0 + (col * a)
        y = y0 + (row * e)
        return (x, y)


def parse_utm_crs(crs: str) -> tuple[int, bool]:
    """Return ``(zone, is_southern_hemisphere)`` for a WGS84 UTM EPSG code."""
    match = _UTM_CRS_RE.fullmatch(crs.strip().upper())
    if not match:
        raise ValueError(
            f"Unsupported CRS '{crs}': expected WGS84 UTM EPSG:326xx or EPSG:327xx"
        )
    zone = int(match.group("zone"))
    is_south = match.group("hemi") == "7"
    return zone, is_south


def wgs84_to_utm(lat: float, lon: float, crs: str) -> tuple[float, float]:
    """Project WGS84 ``(lat, lon)`` degrees into the requested UTM CRS ``(easting, northing)``."""
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"Invalid WGS84 coordinates: lat={lat}, lon={lon}")
    zone, is_south = parse_utm_crs(crs)
    lon0_deg = (zone - 1) * 6 - 180 + 3
    phi = math.radians(lat)
    lam = math.radians(lon)
    lam0 = math.radians(lon0_deg)

    sin_phi = math.sin(phi)
    cos_phi = math.cos(phi)
    tan_phi = math.tan(phi)

    n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_phi * sin_phi)
    t = tan_phi * tan_phi
    c = _WGS84_EP2 * cos_phi * cos_phi
    a = cos_phi * (lam - lam0)

    e4 = _WGS84_E2 * _WGS84_E2
    e6 = e4 * _WGS84_E2
    m = _WGS84_A * (
        (1.0 - _WGS84_E2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * _WGS84_E2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0)
        * math.sin(2.0 * phi)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * phi)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * phi)
    )

    easting = (
        _UTM_K0
        * n
        * (
            a
            + (1.0 - t + c) * (a**3) / 6.0
            + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * _WGS84_EP2)
            * (a**5)
            / 120.0
        )
        + 500_000.0
    )
    northing = _UTM_K0 * (
        m
        + n
        * tan_phi
        * (
            (a * a) / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * (a**4) / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * _WGS84_EP2)
            * (a**6)
            / 720.0
        )
    )
    if is_south:
        northing += 10_000_000.0
    return (easting, northing)


class PixelBBox(BaseModel):
    """Half-open pixel bounding box ``[min_col, max_col) x [min_row, max_row)``."""

    model_config = ConfigDict(frozen=True)

    min_col: int = Field(ge=0)
    min_row: int = Field(ge=0)
    max_col: int = Field(ge=0)
    max_row: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_order(self) -> PixelBBox:
        if self.max_col < self.min_col or self.max_row < self.min_row:
            raise ValueError("PixelBBox max coordinates must be >= min coordinates")
        return self

    @property
    def width_px(self) -> int:
        return self.max_col - self.min_col

    @property
    def height_px(self) -> int:
        return self.max_row - self.min_row

    @property
    def is_empty(self) -> bool:
        return self.width_px == 0 or self.height_px == 0


class PatchCoord(BaseModel):
    """Model inference patch tile coordinate and pixel window."""

    model_config = ConfigDict(frozen=True)

    patch_row: int = Field(ge=0)
    patch_col: int = Field(ge=0)
    pixel_bbox: PixelBBox
    clipped: bool
    intersects_footprint: bool = True


class ClusterInferenceFootprint(BaseModel):
    """Mapping from an AlertCluster footprint to inference bbox and patch grid coords."""

    model_config = ConfigDict(frozen=True)

    cluster_id: str = Field(min_length=1)
    source_alert_ids: tuple[str, ...] = Field(min_length=1)
    distinct_dates: tuple[str, ...] = Field(min_length=1)
    is_singleton: bool
    crs: str = Field(min_length=1)
    buffer_m: float = Field(ge=0.0)
    patch_size: int = Field(gt=0)
    footprint_bbox_crs: tuple[float, float, float, float]
    inference_bbox: PixelBBox
    patch_coords: tuple[PatchCoord, ...]
    in_bounds: bool
    clipped_to_grid: bool
    notes: str | None = None


def map_cluster_to_patches(
    cluster: AlertCluster,
    grid: RasterGridSpec,
    *,
    buffer_m: float = 250.0,
    patch_size: int = 256,
) -> ClusterInferenceFootprint:
    """Map an ``AlertCluster`` footprint to a clamped pixel bbox and patch grid coords.

    The footprint spans every alert point in ``cluster.alerts`` expanded by
    ``buffer_m`` meters on all four sides in the raster's UTM CRS. Distinct
    source alert IDs, report dates, and singleton status are preserved intact.
    """
    if not cluster.alerts:
        raise ValueError(f"Cluster '{cluster.cluster_id}' contains no alerts")
    if buffer_m < 0:
        raise ValueError(f"buffer_m must be non-negative, got {buffer_m}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")

    projected_points = [
        wgs84_to_utm(alert.latitude, alert.longitude, grid.crs)
        for alert in cluster.alerts
    ]
    xs = [pt[0] for pt in projected_points]
    ys = [pt[1] for pt in projected_points]

    min_x = min(xs) - buffer_m
    max_x = max(xs) + buffer_m
    min_y = min(ys) - buffer_m
    max_y = max(ys) + buffer_m

    # Upper-left corner (min_x, max_y) maps to (min_col, min_row) for north-up grids.
    raw_min_col_f, raw_min_row_f = grid.projected_to_pixel(min_x, max_y)
    raw_max_col_f, raw_max_row_f = grid.projected_to_pixel(max_x, min_y)

    raw_min_col = math.floor(raw_min_col_f)
    raw_min_row = math.floor(raw_min_row_f)
    raw_max_col = math.ceil(raw_max_col_f)
    raw_max_row = math.ceil(raw_max_row_f)

    # Ensure zero-area singleton with buffer_m == 0 still spans the containing pixel.
    if raw_max_col == raw_min_col:
        raw_max_col += 1
    if raw_max_row == raw_min_row:
        raw_max_row += 1

    clipped_to_grid = (
        raw_min_col < 0
        or raw_min_row < 0
        or raw_max_col > grid.width
        or raw_max_row > grid.height
    )

    clamped_min_col = max(0, min(grid.width, raw_min_col))
    clamped_min_row = max(0, min(grid.height, raw_min_row))
    clamped_max_col = max(0, min(grid.width, raw_max_col))
    clamped_max_row = max(0, min(grid.height, raw_max_row))

    in_bounds = clamped_max_col > clamped_min_col and clamped_max_row > clamped_min_row
    notes: str | None = None

    if not in_bounds:
        inference_bbox = PixelBBox(min_col=0, min_row=0, max_col=0, max_row=0)
        patches: tuple[PatchCoord, ...] = ()
        notes = "Cluster footprint lies completely outside the raster grid bounds."
    else:
        inference_bbox = PixelBBox(
            min_col=clamped_min_col,
            min_row=clamped_min_row,
            max_col=clamped_max_col,
            max_row=clamped_max_row,
        )
        first_patch_col = inference_bbox.min_col // patch_size
        last_patch_col = (inference_bbox.max_col - 1) // patch_size
        first_patch_row = inference_bbox.min_row // patch_size
        last_patch_row = (inference_bbox.max_row - 1) // patch_size

        patch_list: list[PatchCoord] = []
        for p_row in range(first_patch_row, last_patch_row + 1):
            row_start = p_row * patch_size
            row_end = row_start + patch_size
            clamped_row_end = min(row_end, grid.height)
            for p_col in range(first_patch_col, last_patch_col + 1):
                col_start = p_col * patch_size
                col_end = col_start + patch_size
                clamped_col_end = min(col_end, grid.width)
                patch_list.append(
                    PatchCoord(
                        patch_row=p_row,
                        patch_col=p_col,
                        pixel_bbox=PixelBBox(
                            min_col=col_start,
                            min_row=row_start,
                            max_col=clamped_col_end,
                            max_row=clamped_row_end,
                        ),
                        clipped=(clamped_col_end < col_end or clamped_row_end < row_end),
                        intersects_footprint=True,
                    )
                )
        patches = tuple(patch_list)
        if clipped_to_grid:
            notes = "Cluster footprint extended beyond raster bounds and was clipped."

    return ClusterInferenceFootprint(
        cluster_id=cluster.cluster_id,
        source_alert_ids=tuple(alert.source_alert_id for alert in cluster.alerts),
        distinct_dates=cluster.distinct_dates,
        is_singleton=cluster.is_singleton,
        crs=grid.crs,
        buffer_m=buffer_m,
        patch_size=patch_size,
        footprint_bbox_crs=(
            round(min_x, 3),
            round(min_y, 3),
            round(max_x, 3),
            round(max_y, 3),
        ),
        inference_bbox=inference_bbox,
        patch_coords=patches,
        in_bounds=in_bounds,
        clipped_to_grid=clipped_to_grid,
        notes=notes,
    )


def map_clusters_to_patches(
    clusters: Sequence[AlertCluster],
    grid: RasterGridSpec,
    *,
    buffer_m: float = 250.0,
    patch_size: int = 256,
) -> list[ClusterInferenceFootprint]:
    """Map a sequence of ``AlertCluster`` objects onto the shared raster patch grid."""
    return [
        map_cluster_to_patches(
            cluster,
            grid,
            buffer_m=buffer_m,
            patch_size=patch_size,
        )
        for cluster in clusters
    ]
