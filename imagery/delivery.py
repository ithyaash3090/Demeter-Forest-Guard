"""Publish a local five-case directory from the Phase 3 archive inventory."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import rasterio
from PIL import Image

from .contract import asset_path
from .ndvi import build_ndvi
from .payload import payload
from .phase3 import SITES, digest, load, save


def unpack(archive, expected, target):
    """Read only inventoried members. Reject duplicate and case-colliding paths."""
    if digest(archive) != expected:
        raise ValueError(f"Archive checksum mismatch for {archive.name}")
    with ZipFile(archive) as z:
        names = z.namelist()
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError("Ambiguous member names")
        for name in names:
            asset_path(name)
        report = json.loads(z.read("review.json"))
        hashes = report["sha256"]
        if "review.json" in hashes or set(names) != {"review.json", *hashes}:
            raise ValueError("Unexpected archive inventory")
        for name in names:
            data = z.read(name)
            if name != "review.json" and hashlib.sha256(data).hexdigest() != hashes[name]:
                raise ValueError(f"Member digest mismatch for {name}")
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    return report


def read_png(path, size, mode):
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != tuple(size) or image.mode != mode:
            raise ValueError(f"Unexpected image layout for {path.name}")
        return np.asarray(image)


def verify_frame(folder, original, frame, reference, layer, report):
    role = frame["role"]
    size = frame["grid"]["size"]
    assets = frame["provenance"]["assets"]
    expected = {"image", "valid", "usable", "cloud", "shadow", "other", "obscured", "outline"}
    observed = role != "A" and layer["observed_pixels"] > 0
    if observed:
        expected.add("heatmap")
    if set(assets) != expected:
        raise ValueError(f"Missing or unexpected layers for {role}")
    pixels = {}
    for key, asset in assets.items():
        filename = "decline" if key == "heatmap" else key
        if asset["path"] != f"{role}/{filename}.png":
            raise ValueError(f"Wrong acquisition or layer for {role}/{key}")
        mode = {"image": "RGB", "valid": "L", "outline": "RGBA",
                "obscured": "RGBA", "heatmap": "RGBA"}.get(key, "1")
        pixels[key] = read_png(folder / asset["path"], size, mode)
    if not np.array_equal(pixels["image"], read_png(original / reference["image"], size, "RGB")):
        raise ValueError(f"RGB differs from source at {role}")
    for key, ref in (("usable", "valid"), ("cloud", "cloud_mask")):
        if not np.array_equal(pixels[key], read_png(original / reference[ref], size, "L") != 0):
            raise ValueError(f"{key} differs from source at {role}")
    classes = ("usable", "cloud", "shadow", "other")
    if not np.all(sum(pixels[key] for key in classes) == 1):
        raise ValueError("Scene classes do not partition the tile")
    for key in classes:
        if int(pixels[key].sum()) != frame["provenance"]["coverage"][key]["pixels"]:
            raise ValueError(f"Incorrect {key} coverage for {role}")
    if not np.array_equal(pixels["obscured"][:, :, 3] > 0, pixels["cloud"] | pixels["shadow"]):
        raise ValueError(f"Incorrect obscuration overlay for {role}")
    if not np.isin(pixels["valid"], (0, 255)).all() or np.any((pixels["valid"] > 0) & ~pixels["usable"]):
        raise ValueError(f"Invalid spectral mask for {role}")
    if np.count_nonzero(pixels["outline"][:, :, 3]) != report["outlines"][role]["pixels"]:
        raise ValueError(f"Incorrect outline for {role}")
    if observed and np.any((pixels["heatmap"][:, :, 3] > 0) & (pixels["valid"] == 0)):
        raise ValueError(f"Heatmap includes hidden pixels at {role}")


def compare_raster(reference, delivered):
    """Compare decoded data and spatial identity independently of TIFF compression."""
    with rasterio.open(reference) as src, rasterio.open(delivered) as dst:
        properties = ("driver", "shape", "crs", "transform", "dtypes", "nodata", "descriptions")
        for key in properties:
            if getattr(src, key) != getattr(dst, key):
                raise ValueError(f"{delivered.name} differs in {key}")
        if src.tags() != dst.tags():
            raise ValueError(f"{delivered.name} has different source tags")
        for _, window in src.block_windows(1):
            expected = src.read(1, window=window)
            actual = dst.read(1, window=window)
            if not np.array_equal(expected, actual):
                row, col = np.argwhere(expected != actual)[0]
                raise ValueError(f"{delivered.name} differs at row {row + window.row_off}, "
                                 f"column {col + window.col_off}")
            if not np.array_equal(src.read_masks(1, window=window), dst.read_masks(1, window=window)):
                raise ValueError(f"{delivered.name} validity mask changed")


def replay_spectral(original, target, report):
    """Recompute NDVI, signed changes and candidate masks from the source bands."""
    with TemporaryDirectory() as work:
        reference = Path(work)
        expected = build_ndvi(original, reference)
        if expected != load(target / "ndvi.json") or expected["layers"] != report["spectral"]:
            raise ValueError("Spectral statistics or acquisition provenance changed")
        for layer in expected["layers"].values():
            name = layer["path"]
            compare_raster(reference / name, target / name)


def deliver_site(site, entry, source, originals, target):
    if entry["archive"] != f"{site}.zip" or entry["manifest"] != f"{site}/case.json":
        raise ValueError("Unexpected site paths")
    original = originals / site / ("cloudy" if site == "para_hotspot_xingu" else "clear")
    report = unpack(source / entry["archive"], entry["sha256"], target)
    case = payload(target, original)
    frames = case["frames"]
    if (case["case_id"] != site or [f["acquired"] for f in frames] != entry["dates"]
            or case["metrics"]["state"] != entry["state"]):
        raise ValueError("Case disagrees with release inventory")
    for frame, ref in zip(frames, load(original / "case.json")["frames"], strict=True):
        layer = case["layer_index"]["frames"][frame["role"]]
        verify_frame(target, original, frame, ref, layer, report)
    replay_spectral(original, target, report)
    save(target / "payload.json", case)
    return dict(manifest=f"{site}/case.json", payload=f"{site}/payload.json",
                viewer=f"{site}/index.html", dates=entry["dates"], state=entry["state"],
                source_zip_sha256=entry["sha256"], payload_sha256=digest(target / "payload.json"))


def landing_page(catalog):
    cards = []
    for site, item in catalog.items():
        dates = " &rarr; ".join(escape(day) for day in item["dates"])
        state = escape(item["state"].replace("_", " ").capitalize())
        cards.append(f'<article><a href="{site}/index.html"><img src="{site}/B/image.png" '
                     f'alt="Observation B for {site}"><strong>{site}</strong></a>'
                     f'<p>{dates}</p><p>{state}</p><a href="{site}/payload.json">Evidence JSON</a></article>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Demeter · Five-site review</title>
<style>body{{font:16px/1.5 system-ui;color:#143e34;background:#edf3ed;max-width:1100px;margin:3% auto;padding:1rem}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:16px}}
article{{background:white;border-radius:14px;padding:16px}}img{{width:100%;display:block;border-radius:8px}}
a{{color:#105849}}strong{{display:block;font-size:1.25rem;margin-top:.5rem}}</style>
<h1>Demeter · Five-site review</h1><p>Select a site to compare three Sentinel-2 acquisitions.
Labels describe imagery quality. No reviewer decisions are included.</p>
<main>{''.join(cards)}</main><p>Contains modified Copernicus Sentinel data.
See each evidence file for dates and attribution.</p></html>"""


def deliver(source, originals, output):
    if output.exists() or any(output.resolve().is_relative_to(p.resolve()) for p in (source, originals)):
        raise ValueError("Choose a fresh destination outside the source directories")
    inventory = load(source / "inventory.json")
    if set(inventory) != set(SITES):
        raise ValueError("Expected all five priority sites")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "delivery"
        catalog = {s: deliver_site(s, inventory[s], source, originals, stage / s) for s in SITES}
        save(stage / "catalog.json", catalog)
        (stage / "index.html").write_text(landing_page(catalog), encoding="utf-8")
        stage.rename(output)
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "originals", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(deliver(args.source, args.originals, args.output), indent=2))
