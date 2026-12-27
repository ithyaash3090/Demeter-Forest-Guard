"""Test registration and reconstruct demo layers using the actual delivered RGB."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.frontend_layers import add_layers
from scripts.stage_frontend_previews import SITES as SITE_INDEX, hotspot_previews, sentinel_previews
from .phase3 import SITES, load


def registration(local, delivered):
    """Estimate integer translation by phase correlation, robust to brightness changes."""
    if local.shape != delivered.shape or local.ndim != 2:
        raise ValueError("Different image grids")
    same = np.array_equal(local, delivered)
    a, b = local.astype(float), delivered.astype(float)
    if not a.std() or not b.std():
        raise ValueError("No texture for registration")
    cross = np.fft.fft2(b - b.mean()) * np.fft.fft2(a - a.mean()).conj()
    phase = np.fft.ifft2(cross / np.maximum(np.abs(cross), 1e-10)).real
    position = np.unravel_index(phase.argmax(), phase.shape)
    offsets = [int(i if i <= length // 2 else i - length)
               for i, length in zip(position, phase.shape)]
    peak = float(phase.max())
    if offsets != [0, 0] or peak < 0.5:
        raise ValueError(f"Registration unresolved or shifted by {offsets}, peak {peak:.3f}")
    return dict(offset_row_col=offsets, peak=peak, identical_luminance=same)


def replay_site(folder, index, sources, fire):
    site = folder.name
    manifest = load(folder / "previews.json")
    if manifest["case_id"] != site:
        raise ValueError("Unexpected site")
    evidence = dict(case_id=site, frames=[])
    results = []
    with TemporaryDirectory() as work:
        root = Path(work)
        paths = []
        for role, original, live in zip("ABC", index["frames"], manifest["frames"], strict=True):
            date, path, _ = sources[site, original["stac_id"]]
            if (date != live["acquired"] or original["role"] != role or
                    any(original[k] != live[k] for k in ("role", "acquired", "stac_id"))):
                raise ValueError("Source scene or acquisition date differs")
            name = f"{role}-{date}.png"
            if live["layers"]["image"] != name or Path(name).name != name:
                raise ValueError("Unexpected image path")
            delivered = folder / name
            with Image.open(path) as base, Image.open(delivered) as rgb:
                result = registration(np.asarray(base.convert("L")), np.asarray(rgb.convert("L")))
                result.update(role=role, acquired=date,
                              identical_rgb=base.convert("RGB").tobytes() == rgb.convert("RGB").tobytes())
            # Reuse the actual grid and SCL, replacing only the preview in the scratch copy.
            scratch = root / role
            scratch.mkdir()
            preview = scratch / "visual_preview.png"
            copyfile(delivered, preview)
            hotspot = path.name in ("visual_rgb.tif", "visual_preview.png")
            for target, suffix in (("visual_rgb.tif", "_10m.tif"), ("SCL.tif", "_SCL.tif")):
                source = target if hotspot else path.name.replace("_RGB.png", suffix)
                copyfile(path.with_name(source), scratch / target)
            paths.append(preview)
            evidence["frames"].append(dict(**original, layers={"image": name}))
            results.append(result)
        add_layers(evidence, paths, root, fire)
        for result, expected, live in zip(results, evidence["frames"], manifest["frames"]):
            for key in ("layers", "usable_fraction", "cloud_fraction", "followup", "threshold", "fire_count"):
                if expected.get(key) != live.get(key):
                    raise ValueError(f"{site}/{live['role']} mismatch in {key}")
            result["overlays"] = []
            for kind, filename in expected["layers"].items():
                if kind == "image":
                    continue
                with Image.open(root / filename) as ref, Image.open(folder / filename) as actual:
                    if not np.array_equal(np.asarray(ref.convert("RGBA")), np.asarray(actual.convert("RGBA"))):
                        raise ValueError(f"Overlay mismatch at {site}/{filename}")
                result["overlays"].append(kind)
    return dict(frames=results, followup=evidence["frames"][2]["followup"])


def replay(root, datasets):
    index = load(SITE_INDEX)
    sources = {}
    for name, loader in (("july_256", hotspot_previews), ("brazil_hackathon", hotspot_previews),
                         ("Sentinel-2", sentinel_previews)):
        directory = datasets / name
        if (directory / ("manifest.csv" if name == "Sentinel-2" else "manifest.json")).exists():
            sources.update(loader(directory))
    fire = datasets / "brazil_hackathon/gfw_alerts/para_viirs_fire_alerts_2026q4.csv"
    if not fire.is_file():
        raise ValueError("The dated fire sample is required for a complete layer replay")
    return {site: replay_site(root / site, index[site], sources, fire) for site in SITES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    print(json.dumps(replay(args.release, args.datasets), indent=2, allow_nan=False))
