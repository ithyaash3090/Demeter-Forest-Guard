"""Prepare browser overlays on the same grid as the source RGB images."""

import csv
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFilter
from rasterio.warp import transform

from imagery.evidence import measure
from imagery.previews import classify
from ml.rgb_diff import compute_rgb_diff


def read_frame(path: Path, *, preview=None):
    """Check the RGB footprint against SCL before upsampling categorical pixels."""
    with Image.open(preview if preview is not None else path) as image:
        rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]
    if path.name in ("visual_preview.png", "visual_rgb.tif"):
        raster = path.with_name("visual_rgb.tif")
        classification = path.with_name("SCL.tif")
    else:
        raster = path.with_name(path.name.replace("_RGB.png", "_10m.tif"))
        classification = path.with_name(path.name.replace("_RGB.png", "_SCL.tif"))

    with rasterio.open(raster) as source, rasterio.open(classification) as scl:
        if (not source.crs or source.crs != scl.crs or source.bounds != scl.bounds
                or source.shape != (height, width) or scl.dtypes != ('uint8',)
                or source.transform.b or source.transform.d
                or source.transform.a <= 0 or source.transform.e >= 0
                or scl.transform.b or scl.transform.d or scl.transform.a <= 0 or scl.transform.e >= 0):
            raise ValueError(f"RGB and classification footprints differ for {path}")
        classes = scl.read(1, out_shape=(height, width), resampling=rasterio.enums.Resampling.nearest)
        coverage = scl.read_masks(1, out_shape=(height, width),
                                  resampling=rasterio.enums.Resampling.nearest)
        valid, cloud = classify(np.where(coverage, classes, 0))
        return rgb, valid, cloud, (source.crs, source.transform, source.shape)


def difference_layers(baseline, current, valid):
    """Use the project's uncalibrated RGB detector on jointly visible pixels."""
    result = compute_rgb_diff(baseline.tolist(), current.tolist(), valid_mask=valid.tolist())
    return render_difference(result, valid)


def render_difference(result, valid):
    scores = np.asarray(result.score_map)
    mask = Image.fromarray(np.asarray(result.binary_mask, dtype="uint8") * 255)
    # Keep the stroke inside changed pixels. Pad first to include the tile boundary.
    padded = Image.new("L", (mask.width + 2, mask.height + 2))
    padded.paste(mask, (1, 1))
    inner = padded.filter(ImageFilter.MinFilter(3)).crop((1, 1, mask.width + 1, mask.height + 1))
    stroke = np.asarray(mask) - np.asarray(inner)
    outline = Image.new("RGBA", mask.size, "#31fff3")
    outline.putalpha(Image.fromarray(stroke))
    heat = np.zeros((*valid.shape, 4), dtype="uint8")
    heat[:, :, 0] = 255
    # Fixed scale across sites. Highlight weak differences without moving the cutoff.
    heat[:, :, 1] = 225 * np.maximum(0, 1 - scores / result.decision_threshold) if result.decision_threshold else 0
    heat[:, :, 3] = np.where(valid, np.minimum(295 * np.sqrt(scores), 220), 0)
    return outline, Image.fromarray(heat), result.decision_threshold


def pair_counts(usable, changed):
    """Count the full A/B or A/C mask independently of follow-up persistence."""
    if (usable.ndim != 2 or usable.dtype != bool or changed.dtype != bool
            or changed.shape != usable.shape or (changed & ~usable).any()):
        raise ValueError("Invalid aligned RGB comparison")
    count = int(usable.sum())
    return dict(total=int(usable.size), usable=count, flagged=int(changed.sum()) if count else None)


def followup_layers(valid_a, valid_b, valid_c, changed_ab, changed_ac):
    """Partition the original flags, never counting new C-only changes as persistent."""
    masks = (valid_a, valid_b, valid_c, changed_ab, changed_ac)
    if any(mask.ndim != 2 or mask.dtype != bool or mask.shape != valid_a.shape for mask in masks):
        raise ValueError("Expected aligned boolean A/B/C masks")
    metrics = measure(*(Image.fromarray(mask) for mask in masks))
    initial = valid_a & valid_b & changed_ab
    visible = initial & valid_c
    # A missing denominator stays null. The map shows counts, including zero.
    summary = {
        "total": int(initial.size),
        "usable_ab": int((valid_a & valid_b).sum()),
        "flagged": metrics["flagged"],
        "visible": metrics["visible"] or 0,
        "persistent": metrics["persistent"] or 0,
        "state": metrics["state"],
    }
    layers = {}
    for name, pixels, color in (
        ("persistent", visible & changed_ac, "#ffb000"),
        ("below", visible & ~changed_ac, "#39ccff"),
        ("obscured", initial & ~valid_c, "#da8cff"),
    ):
        if pixels.any():
            image = Image.new("RGBA", (initial.shape[1], initial.shape[0]), color)
            image.putalpha(Image.fromarray(pixels.astype("uint8") * 210))
            layers[name] = image
    return summary, layers


def fire_layer(csv_path, grid, start, end):
    """Plot only dated VIIRS points within this tile and the comparison interval."""
    if not csv_path.is_file():
        return None, 0
    crs, affine, (height, width) = grid
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        points = [(float(row["longitude"]), float(row["latitude"]))
                  for row in csv.DictReader(handle) if start <= row["alert__date"] <= end]
    if not points:
        return None, 0
    xs, ys = transform("EPSG:4326", crs, *zip(*points))
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    count = 0
    for x, y in zip(xs, ys):
        row, col = rasterio.transform.rowcol(affine, x, y)
        if 0 <= col < width and 0 <= row < height:
            draw.ellipse((col - 4, row - 4, col + 4, row + 4), fill="#e34221", outline="white")
            count += 1
    return image if count else None, count


def usable_hectares(grid, valid):
    """Estimate observable tile area only for the supported 10 m UTM grids."""
    if not isinstance(grid, tuple) or len(grid) != 3:
        return None
    crs, affine, shape = grid
    if not isinstance(crs, rasterio.crs.CRS) or not isinstance(affine, rasterio.Affine):
        return None
    code = crs.to_epsg()
    if not code or code // 100 not in (326, 327) or not 1 <= code % 100 <= 60:
        return None
    if (affine.a, affine.b, affine.d, affine.e) != (10, 0, 0, -10):
        return None
    if valid.dtype != bool or valid.shape != shape:
        raise ValueError("Validity mask does not match the source grid")
    return int(valid.sum()) / 100


def add_layers(index, paths, folder, fire_csv, *, use_staged_rgb=False):
    if len(paths) != 3 or [f["role"] for f in index["frames"]] != list("ABC"):
        raise ValueError("Expected three ordered frames A/B/C")
    if use_staged_rgb:
        observations = [read_frame(path, preview=folder / frame["layers"]["image"])
                        for path, frame in zip(paths, index["frames"], strict=True)]
    else:
        observations = [read_frame(path) for path in paths]
    baseline, baseline_valid, _, grid = observations[0]
    if any(entry[3] != grid for entry in observations):
        raise ValueError("A/B/C raster transforms, dimensions or coordinate systems differ")

    changes = {}
    for frame, (rgb, valid, cloud, _) in zip(index["frames"], observations):
        role = frame["role"]
        frame["usable_fraction"] = float(valid.mean())
        frame["usable_hectares"] = usable_hectares(grid, valid)
        if frame["usable_hectares"] is not None:
            frame["pixel_area_m2"] = abs(grid[1].determinant)
        frame["cloud_fraction"] = float(cloud.mean())
        mask = Image.new("RGBA", (cloud.shape[1], cloud.shape[0]), "white")
        mask.putalpha(Image.fromarray(cloud.astype("uint8") * 185))
        layers = {"cloud": mask}
        if role != "A":
            usable = valid & baseline_valid
            changes[role] = np.zeros_like(usable)
            if usable.any():
                result = compute_rgb_diff(baseline.tolist(), rgb.tolist(), valid_mask=usable.tolist())
                changes[role] = np.asarray(result.binary_mask)
                outline, heat, threshold = render_difference(result, usable)
                layers.update(outline=outline, heatmap=heat)
                frame["threshold"] = threshold
            frame["comparison"] = pair_counts(usable, changes[role])
        if role == "C":
            summary, overlays = followup_layers(
                baseline_valid, observations[1][1], valid, changes["B"], changes["C"]
            )
            frame["followup"] = summary
            layers.update(overlays)
        if role == "C" and fire_csv:
            start = index["frames"][1]["acquired"]
            fire, count = fire_layer(fire_csv, grid, start, frame["acquired"])
            if fire:
                layers["fire"] = fire
                frame["fire_count"] = count
        for name, image in layers.items():
            filename = f"{role}-{frame['acquired']}-{name}.png"
            image.save(folder / filename)
            frame["layers"][name] = filename
