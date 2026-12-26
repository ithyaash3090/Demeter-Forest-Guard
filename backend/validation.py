"""Chronological frame sequence (A < B < C) and shared raster grid validation."""

from __future__ import annotations

import itertools
from datetime import date


def validate_frame_sequence_and_grid(frames: list[dict]) -> None:
    """Enforce A < B < C chronology and identical CRS, size, and affine transform."""
    if not frames:
        return

    roles = [frame.get("role") for frame in frames]
    expected_roles = ["A", "B", "C"][: len(roles)]
    if roles != expected_roles:
        raise ValueError(f"Expected frame roles {expected_roles}, got {roles}")

    dates = [date.fromisoformat(str(frame["acquired"])) for frame in frames]
    for prev_dt, next_dt in itertools.pairwise(dates):
        if not prev_dt < next_dt:
            raise ValueError("Acquisitions must strictly satisfy A < B < C")

    ref_grid = frames[0].get("grid")
    if ref_grid is None:
        raise ValueError("Frame A missing grid metadata")
    if not isinstance(ref_grid, dict):
        raise TypeError("Frame A grid metadata must be a mapping")

    _validate_single_grid(ref_grid, role="A")

    for frame in frames[1:]:
        role = frame.get("role", "?")
        grid = frame.get("grid")
        if grid is None:
            raise ValueError(f"Frame {role} missing grid metadata")
        if not isinstance(grid, dict):
            raise TypeError(f"Frame {role} grid metadata must be a mapping")
        _validate_single_grid(grid, role=role)

        if grid["crs"] != ref_grid["crs"]:
            raise ValueError(
                f"Misaligned CRS on frame {role}: expected {ref_grid['crs']}, got {grid['crs']}"
            )
        if grid["size"] != ref_grid["size"]:
            raise ValueError(
                f"Misaligned dimensions on frame {role}: expected {ref_grid['size']}, got {grid['size']}"
            )
        if grid["transform"] != ref_grid["transform"]:
            raise ValueError(
                f"Misaligned affine transform on frame {role}: expected {ref_grid['transform']}, got {grid['transform']}"
            )


def _validate_single_grid(grid: dict, *, role: str) -> None:
    crs = grid.get("crs")
    size = grid.get("size")
    transform = grid.get("transform")
    pixel_size_m = grid.get("pixel_size_m")

    if not crs or not isinstance(crs, str):
        raise ValueError(f"Frame {role} has missing or invalid CRS")
    if not isinstance(size, list) or len(size) != 2 or any(dim <= 0 for dim in size):
        raise ValueError(f"Frame {role} has invalid grid dimensions: {size}")
    if not isinstance(transform, list) or len(transform) != 6:
        raise ValueError(f"Frame {role} has invalid affine transform: {transform}")
    if transform[0] == 0 or transform[4] == 0:
        raise ValueError(f"Frame {role} has zero pixel scale in affine transform: {transform}")
    if pixel_size_m is not None and pixel_size_m <= 0:
        raise ValueError(f"Frame {role} has non-positive pixel_size_m: {pixel_size_m}")
