"""Prepare browser overlays on the same grid as the source RGB images."""

import csv
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFilter
from rasterio.warp import transform

from imagery.previews import classify
from ml.rgb_diff import compute_rgb_diff


def read_frame(path: Path):
    """Check the RGB footprint against SCL before upsampling categorical pixels."""
    with Image.open(path) as image:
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
                or source.shape != (height, width) or scl.count != 1
                or source.transform.b or source.transform.d
                or source.transform.a <= 0 or source.transform.e >= 0
                or scl.transform.b or scl.transform.d or scl.transform.a <= 0 or scl.transform.e >= 0):
            raise ValueError(f"RGB and classification footprints differ for {path}")
        classes = scl.read(1, out_shape=(height, width), resampling=rasterio.enums.Resampling.nearest)
        valid, cloud = classify(classes)
        return rgb, valid, cloud, (source.crs, source.transform, source.shape)


def difference_layers(baseline, current, valid):
    """Use the project's uncalibrated RGB detector on jointly visible pixels."""
    result = compute_rgb_diff(baseline.tolist(), current.tolist(), valid_mask=valid.tolist())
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
    heat[:, :, 1] = 200 * (1 - scores)
    heat[:, :, 3] = np.where(valid, np.minimum(scores * 400, 220), 0)
    return outline, Image.fromarray(heat), result.decision_threshold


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


def add_layers(index, paths, folder, fire_csv):
    observations = [read_frame(path) for path in paths]
    baseline, baseline_valid, _, grid = observations[0]
    if any(entry[3] != grid for entry in observations):
        raise ValueError("A/B/C raster transforms, dimensions or coordinate systems differ")

    for frame, (rgb, valid, cloud, _) in zip(index["frames"], observations):
        role = frame["role"]
        frame["usable_fraction"] = float(valid.mean())
        frame["cloud_fraction"] = float(cloud.mean())
        mask = Image.new("RGBA", (cloud.shape[1], cloud.shape[0]), "white")
        mask.putalpha(Image.fromarray(cloud.astype("uint8") * 185))
        layers = {"cloud": mask}
        if role != "A" and (valid & baseline_valid).any():
            outline, heat, threshold = difference_layers(baseline, rgb, valid & baseline_valid)
            layers.update(outline=outline, heatmap=heat)
            frame["threshold"] = threshold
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
