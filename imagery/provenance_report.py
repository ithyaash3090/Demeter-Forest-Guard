"""Generate a portable provenance record from the five local Sentinel-2 demo series."""

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import rasterio
from rasterio.warp import transform

from .align import BANDS, grid_of
from .phase3 import SITES, digest, load
from .previews import classify

INDEX = Path(__file__).resolve().parents[1] / "frontend/src/sites.json"


def identify(frame, observations):
    matches = [(key, row) for key, row in observations.items()
               if row.get("index_scene_id", row["stac_id"]) == frame["stac_id"]]
    if len(matches) != 1:
        raise ValueError("Expected one matching catalogue row")
    key, row = matches[0]
    expected = {"A": {"A_before"}, "B": {"B_alert"}, "C": {"C_clear", "C_cloudy"}}
    stamp = datetime.fromisoformat(row["datetime"])
    if (key not in expected[frame["role"]] or stamp.utcoffset() != timedelta(0)
            or stamp.date().isoformat() != frame["acquired"]):
        raise ValueError("Unexpected role or UTC acquisition")
    day = stamp.strftime("%Y%m%d")
    match = re.fullmatch(rf"(S2[A-Z])_(\d{{2}}[A-Z]{{3}})_{day}_\d+_L2A", row["stac_id"])
    if not match or ("index_scene_id" in row and not re.fullmatch(
            rf"{match[1]}_T{match[2]}_{day}T\d{{6}}_L2A", row["index_scene_id"])):
        raise ValueError("Catalogue platform, tile or acquisition mismatch")
    return key, dict(role=frame["role"], acquired_utc=row["datetime"], scene=row["stac_id"],
                     index_label=frame["stac_id"], attribution=f"Contains modified Copernicus Sentinel data {stamp.year}")


def inspect_frame(folder, record, grid=None):
    files = {}
    for key, name in BANDS.items():
        path = folder / name
        with rasterio.open(path) as src:
            current = grid_of(src)
            grid = grid or current
            expected = {"rgb": ("uint8",) * 3, "scl": ("uint8",)}.get(key, ("uint16",))
            if (current != grid or src.dtypes != expected
                    or src.tags().get("scene", record["scene"]) != record["scene"]):
                raise ValueError(f"Unexpected grid, type or scene for {name}")
            if key == "scl":
                valid, cloud = classify(src.read(1, masked=True).filled(0))
                coverage = dict(usable=int(valid.sum()), cloud=int(cloud.sum()),
                                other=int((~(valid | cloud)).sum()))
        files[name] = digest(path)
    return grid, dict(**record, scl_pixels=coverage, sha256=files)


def report(datasets):
    index = load(INDEX)
    result = {}
    for source in ("july_256", "brazil_hackathon"):
        root = datasets / source
        for site in load(root / "manifest.json")["sites"]:
            name = site["site_id"]
            if name not in SITES:
                continue
            if name in result:
                raise ValueError("Ambiguous dataset for site")
            meta = index[name]
            grid, frames = None, []
            for role, frame in zip("ABC", meta["frames"], strict=True):
                if role != frame["role"] or (frames and frames[-1]["acquired_utc"][:10] >= frame["acquired"]):
                    raise ValueError("Expected ordered A/B/C acquisitions")
                key, record = identify(frame, site["observations"])
                folder = root / "sentinel2" / name / key
                grid, entry = inspect_frame(folder, record, grid)
                frames.append(entry)
            x, y = transform("EPSG:4326", grid["crs"], [meta["longitude"]], [meta["latitude"]])
            col, row = ~rasterio.Affine(*grid["transform"]) * (x[0], y[0])
            if not (0 <= col < grid["size"][0] and 0 <= row < grid["size"][1]):
                raise ValueError("Indexed location outside source grid")
            result[name] = dict(dataset=source, grid=grid, frames=frames,
                                preview="B04/B03/B02 gamma 1.5" if source == "july_256" else "vendor visual")
    if result.keys() != set(SITES):
        raise ValueError("Missing walkthrough site")
    return dict(source="Copernicus Sentinel-2 L2A via Earth Search", sites=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    print(json.dumps(report(parser.parse_args().datasets), indent=2, sort_keys=True))
