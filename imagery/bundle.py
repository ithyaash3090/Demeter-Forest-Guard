"""Package a three-date preview directory for an offline Phase 1 handoff."""

import argparse
import hashlib
import json
import zipfile
from html import escape
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from .evidence import validate_sequence

LAYERS = ("rgb", "scl", "red", "green", "blue", "nir", "image", "cloud", "valid", "cloud_mask")


def review_page(case):
    """Offline contact sheet. All links resolve within the extracted archive."""
    columns = []
    for frame in case["frames"]:
        layers = "".join(
            f'<figure><figcaption>{label}</figcaption><img src="{quote(frame[key])}" alt="{label}"></figure>'
            for key, label in (("image", "Sentinel-2 RGB"), ("valid", "Usable pixels in white"),
                               ("cloud_mask", "Cloud pixels in white"))
        )
        columns.append(f"""<section><h2>{frame['role']} &nbsp; {escape(frame['acquired'])}</h2>
            <code>{escape(frame['stac_id'])}</code>
            <p>{frame['valid_fraction']:.2%} usable, {frame['cloud_fraction']:.2%} cloud</p>
            {layers}</section>""")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Demeter imagery review</title>
    <style>body{{font:16px system-ui;color:#153d32;background:#f5f6ef;margin:3%}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:20px}}
    figure{{margin:12px 0}}img{{width:100%;display:block;margin-top:6px}}code{{overflow-wrap:anywhere}}</style>
    <h1>{escape(case['case_id'])}</h1><a href="case.json">Evidence manifest</a>
    <p>Fractions cover each whole tile. Shadows and missing pixels also reduce usable area.</p>
    <main>{''.join(columns)}</main><footer>{escape(case['attribution'])}</footer></html>"""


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
    (folder / "index.html").write_text(review_page(case), encoding="utf-8")
    manifest = folder / "case.json"
    manifest.write_text(json.dumps(case, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    archive = folder.parent / (folder.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for name in ("case.json", "index.html", *hashes):
            out.write(folder / name, name)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(package(parser.parse_args().folder))
