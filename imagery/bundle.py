"""Package a three-date preview directory for an offline Phase 1 handoff."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from PIL import Image

from .evidence import validate_sequence

LAYERS = ("rgb", "scl", "red", "green", "blue", "nir", "image", "cloud", "valid", "cloud_mask")


def package(folder):
    folder = folder.resolve()
    case = json.loads((folder / "previews.json").read_text(encoding="utf-8"))
    validate_sequence(case["frames"])
    hashes = {}
    for frame in case["frames"]:
        if case["overlays"][frame["role"]] != frame["cloud"]:
            raise ValueError("Cloud overlay belongs to a different frame")
        for layer in LAYERS:
            name = frame[layer]
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or path.relative_to(folder).as_posix() != name:
                raise ValueError("Invalid bundle path")
            if name in hashes:
                raise ValueError("Repeated layer path")
            with Image.open(path) as image:
                image.load()
                if list(image.size) != frame["grid"]["size"]:
                    raise ValueError(f"Wrong dimensions for {name}")
                if layer in ("valid", "cloud_mask"):
                    counts = image.histogram()
                    if image.mode != "L" or sum(counts[1:255]):
                        raise ValueError(f"Expected a binary mask for {name}")
                    key = "valid_fraction" if layer == "valid" else "cloud_fraction"
                    if counts[255] / sum(counts) != frame[key]:
                        raise ValueError(f"Mask disagrees with {key}")
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    years = sorted({frame["acquired"][:4] for frame in case["frames"]})
    case["attribution"] = f"Contains modified Copernicus Sentinel data ({', '.join(years)})."
    case["sha256"] = hashes
    manifest = folder / "case.json"
    manifest.write_text(json.dumps(case, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    archive = folder.parent / (folder.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for name in ("case.json", *hashes):
            out.write(folder / name, name)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(package(parser.parse_args().folder))
