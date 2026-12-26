"""Phase 2 checkpoint validation: model vs. RGB-diff alignment against imagery rasters.

This module verifies that outputs produced by both the PyTorch Siamese U-Net
(``ml.siamese_unet.SiameseUNetResNet34``) and the RGB difference baseline
(``ml.rgb_diff.compute_rgb_diff``) match Bavan's imagery raster dimensions,
CRS, pixel scale, and affine transform metadata without silent resizing or
uncalibrated confidence claims.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

from ml.change_map_contract import ChangeMapContract, build_default_uncalibrated_contract
from ml.cluster_patches import RasterGridSpec
from ml.rgb_diff import RGBDiffResult, compute_rgb_diff
from ml.siamese_unet import TORCH_AVAILABLE, TORCHVISION_AVAILABLE, resolve_device

if TORCH_AVAILABLE:
    import torch

    from ml.siamese_unet import SiameseUNetResNet34


class RasterAlignmentReport(BaseModel):
    """Structured Phase 2 checkpoint report for ML-to-imagery raster alignment."""

    case_id: str = Field(min_length=1)
    expected_width: int = Field(gt=0)
    expected_height: int = Field(gt=0)
    expected_crs: str = Field(min_length=1)
    expected_pixel_size_m: float = Field(gt=0.0)
    rgb_diff_aligned: bool
    siamese_aligned: bool | None = None
    contract_aligned: bool
    grid_aligned: bool
    errors: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.grid_aligned
            and self.rgb_diff_aligned
            and self.contract_aligned
            and (self.siamese_aligned is not False)
            and not self.errors
        )


def extract_consensus_raster_grid(case_manifest: Mapping[str, Any]) -> RasterGridSpec:
    """Validate all frames in a case manifest share one north-up raster grid."""
    frames = case_manifest.get("frames")
    if not isinstance(frames, Sequence) or not frames:
        raise ValueError("case_manifest must contain a non-empty 'frames' sequence")

    reference = RasterGridSpec.from_frame_grid(frames[0]["grid"])
    for idx, frame in enumerate(frames[1:], start=1):
        candidate = RasterGridSpec.from_frame_grid(frame["grid"])
        if candidate != reference:
            raise ValueError(
                f"Frame {idx} ({frame.get('role', '?')}) grid {candidate.model_dump()} "
                f"is misaligned with frame 0 grid {reference.model_dump()}"
            )
    return reference


def _coerce_score_grid(score_map: Any) -> list[list[float]]:
    """Convert a 2D sequence or 2D/3D/4D PyTorch tensor into an HxW float grid."""
    if TORCH_AVAILABLE and isinstance(score_map, torch.Tensor):
        tensor = score_map.detach().cpu()
        if tensor.ndim == 4:
            if tensor.shape[0] != 1 or tensor.shape[1] != 1:
                raise ValueError(
                    f"Expected 4D score tensor shape (1, 1, H, W), got {tuple(tensor.shape)}"
                )
            tensor = tensor[0, 0]
        elif tensor.ndim == 3:
            if tensor.shape[0] != 1:
                raise ValueError(
                    f"Expected 3D score tensor shape (1, H, W), got {tuple(tensor.shape)}"
                )
            tensor = tensor[0]
        elif tensor.ndim != 2:
            raise ValueError(
                f"Expected 2D/3D/4D score tensor, got {tensor.ndim}D"
            )
        return tensor.tolist()

    if not isinstance(score_map, Sequence) or isinstance(score_map, (str, bytes)):
        raise ValueError("siamese_score_map must be a 2D sequence or torch.Tensor")
    return [[float(v) for v in row] for row in score_map]


def _check_score_grid_shape_and_range(
    grid: Sequence[Sequence[float]],
    *,
    expected_width: int,
    expected_height: int,
    label: str,
) -> list[str]:
    errors: list[str] = []
    if len(grid) != expected_height:
        errors.append(
            f"{label} height {len(grid)} != expected raster height {expected_height}"
        )
        return errors
    for row_idx, row in enumerate(grid):
        if len(row) != expected_width:
            errors.append(
                f"{label} row {row_idx} width {len(row)} != expected raster width {expected_width}"
            )
            return errors
        for col_idx, val in enumerate(row):
            fval = float(val)
            if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
                errors.append(
                    f"{label} value at ({row_idx}, {col_idx}) out of [0, 1]: {val}"
                )
                return errors
    return errors


def validate_output_alignment_against_raster(
    case_manifest: Mapping[str, Any],
    rgb_result: RGBDiffResult,
    *,
    siamese_score_map: Any | None = None,
    contract: ChangeMapContract | None = None,
    allow_rgb_fallback: bool = True,
    strict: bool = False,
) -> RasterAlignmentReport:
    """Validate RGB-diff and optional Siamese U-Net outputs against Bavan's raster grid."""
    case_id = str(case_manifest.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("case_manifest must include a non-empty 'case_id'")

    grid = extract_consensus_raster_grid(case_manifest)
    errors: list[str] = []

    rgb_errors: list[str] = []
    if (rgb_result.width, rgb_result.height) != (grid.width, grid.height):
        rgb_errors.append(
            f"RGBDiffResult dimensions {(rgb_result.width, rgb_result.height)} "
            f"!= raster dimensions {(grid.width, grid.height)}"
        )
    rgb_errors.extend(
        _check_score_grid_shape_and_range(
            rgb_result.score_map,
            expected_width=grid.width,
            expected_height=grid.height,
            label="rgb_diff.score_map",
        )
    )
    if len(rgb_result.binary_mask) != grid.height or any(
        len(row) != grid.width for row in rgb_result.binary_mask
    ):
        rgb_errors.append(
            f"rgb_diff.binary_mask dimensions do not match {(grid.width, grid.height)}"
        )
    errors.extend(rgb_errors)
    rgb_aligned = not rgb_errors

    siamese_aligned: bool | None = None
    if siamese_score_map is not None:
        siamese_grid = _coerce_score_grid(siamese_score_map)
        siamese_errors = _check_score_grid_shape_and_range(
            siamese_grid,
            expected_width=grid.width,
            expected_height=grid.height,
            label="siamese_unet.score_map",
        )
        errors.extend(siamese_errors)
        siamese_aligned = not siamese_errors
    elif not allow_rgb_fallback:
        errors.append("siamese_score_map is required when allow_rgb_fallback=False")
        siamese_aligned = False

    contract_errors: list[str] = []
    if contract is not None:
        if contract.case_id != case_id:
            contract_errors.append(
                f"Contract case_id '{contract.case_id}' != manifest case_id '{case_id}'"
            )
        if contract.grid.size != (grid.width, grid.height):
            contract_errors.append(
                f"Contract grid size {contract.grid.size} != raster size {(grid.width, grid.height)}"
            )
        if contract.grid.crs != grid.crs:
            contract_errors.append(
                f"Contract CRS '{contract.grid.crs}' != raster CRS '{grid.crs}'"
            )
        if contract.grid.pixel_size_m != grid.pixel_size_m:
            contract_errors.append(
                f"Contract pixel_size_m {contract.grid.pixel_size_m} != raster {grid.pixel_size_m}"
            )
        if contract.grid.transform is not None and contract.grid.transform != grid.transform:
            contract_errors.append(
                f"Contract transform {contract.grid.transform} != raster {grid.transform}"
            )
        if contract.confidence_available:
            contract_errors.append(
                "Uncalibrated Phase 2 outputs must declare confidence_available=False"
            )
    errors.extend(contract_errors)

    report = RasterAlignmentReport(
        case_id=case_id,
        expected_width=grid.width,
        expected_height=grid.height,
        expected_crs=grid.crs,
        expected_pixel_size_m=grid.pixel_size_m,
        rgb_diff_aligned=rgb_aligned,
        siamese_aligned=siamese_aligned,
        contract_aligned=not contract_errors,
        grid_aligned=True,
        errors=errors,
    )
    if strict and not report.passed:
        raise ValueError("; ".join(report.errors))
    return report


def _load_rgb_and_valid(
    folder: Path, frame: Mapping[str, Any]
) -> tuple[list[list[list[int]]], list[list[bool]]]:
    rgb_img = Image.open(folder / frame["image"]).convert("RGB")
    valid_img = Image.open(folder / frame["valid"]).convert("1")
    width, height = rgb_img.size
    if valid_img.size != (width, height):
        raise ValueError(
            f"Frame {frame['role']} valid mask size {valid_img.size} != image size {(width, height)}"
        )
    rgb_pixels = list(rgb_img.getdata())
    valid_pixels = list(valid_img.getdata())
    rgb_grid = [
        [list(rgb_pixels[y * width + x]) for x in range(width)] for y in range(height)
    ]
    valid_grid = [
        [bool(valid_pixels[y * width + x]) for x in range(width)] for y in range(height)
    ]
    return rgb_grid, valid_grid


def validate_live_imagery_bundle_alignment(
    case_dir: str | Path,
    *,
    siamese_model: Any | None = None,
    device: Literal["auto", "cpu", "cuda"] = "cpu",
    allow_rgb_fallback: bool = True,
    strict: bool = True,
) -> RasterAlignmentReport:
    """Load an imagery case bundle (e.g. ``imagery/demo.py``) and validate ML alignment."""
    folder = Path(case_dir)
    manifest = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    grid = extract_consensus_raster_grid(manifest)

    frames_by_role = {frame["role"]: frame for frame in manifest["frames"]}
    a_rgb, a_valid = _load_rgb_and_valid(folder, frames_by_role["A"])
    b_rgb, b_valid = _load_rgb_and_valid(folder, frames_by_role["B"])

    ab_valid = [
        [a_valid[y][x] and b_valid[y][x] for x in range(grid.width)]
        for y in range(grid.height)
    ]
    rgb_result = compute_rgb_diff(a_rgb, b_rgb, valid_mask=ab_valid)

    siamese_scores: Any | None = None
    if siamese_model is not None or (TORCH_AVAILABLE and TORCHVISION_AVAILABLE):
        resolved_device = resolve_device(device)
        net = (
            siamese_model.to(resolved_device)
            if siamese_model is not None
            else SiameseUNetResNet34(in_channels=3, pretrained_encoder=False).to(
                resolved_device
            )
        )
        net.eval()
        chw_a = [
            [[a_rgb[y][x][c] / 255.0 for x in range(grid.width)] for y in range(grid.height)]
            for c in range(3)
        ]
        chw_b = [
            [[b_rgb[y][x][c] / 255.0 for x in range(grid.width)] for y in range(grid.height)]
            for c in range(3)
        ]
        a_t = torch.tensor(chw_a, dtype=torch.float32, device=resolved_device).unsqueeze(0)
        b_t = torch.tensor(chw_b, dtype=torch.float32, device=resolved_device).unsqueeze(0)
        with torch.no_grad():
            siamese_scores = net.predict_raw_score_map(a_t, b_t)

    contract = build_default_uncalibrated_contract(
        manifest["case_id"],
        crs=grid.crs,
        size=(grid.width, grid.height),
        pixel_size_m=grid.pixel_size_m,
        transform=grid.transform,
        model_name="siamese_unet_resnet34"
        if siamese_scores is not None
        else "rgb_diff_baseline",
    )

    return validate_output_alignment_against_raster(
        manifest,
        rgb_result,
        siamese_score_map=siamese_scores,
        contract=contract,
        allow_rgb_fallback=allow_rgb_fallback,
        strict=strict,
    )
