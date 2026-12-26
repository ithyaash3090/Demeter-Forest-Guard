"""Package a three-date preview directory for an offline Phase 1 handoff."""

import argparse
import hashlib
import json
import zipfile
import re
from string import Template
from tempfile import NamedTemporaryFile
from html import escape
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from .evidence import validate_sequence

LAYERS = ("rgb", "scl", "red", "green", "blue", "nir", "image", "cloud", "valid", "cloud_mask")


def review_page(case):
    """Offline contact sheet. All links resolve within the extracted archive."""
    frames = case["frames"]
    layers = {"image": "True color", "valid": "Usable pixels in white",
              "cloud_mask": "Cloud pixels in white"}
    if all("classification" in f for f in frames):
        layers["classification"] = "Scene classes"
    controls = "".join(
        f'<button data-layer="{key}" aria-pressed="{str(key == "image").lower()}">{label}</button>'
        for key, label in layers.items()
    )
    legend = ""
    for entry in case.get("scl_legend", []):
        color = entry["color"]
        if not re.fullmatch("#[A-Fa-f0-9]{6}", color):
            raise ValueError("Invalid legend color")
        if any(f.get("scl_counts", {}).get(str(entry["value"])) for f in frames):
            legend += f'<span><i style="background:{color}"></i>{escape(entry["label"])}</span>'
    columns = []
    for frame in frames:
        label = escape(frame["role"] + " / " + frame["acquired"])
        images = "".join(
            f'<img data-layer="{key}" src="{quote(frame[key])}" alt="{label} {text}"'
            + (">" if key == "image" else " hidden>")
            for key, text in layers.items()
        )
        veg = (f'<p><b>{frame["vegetation_fraction"]:.1%}</b> vegetation</p>'
               if "vegetation_fraction" in frame else "")
        columns.append(f"""<section><h2>{label}</h2>
            <div class="tile" tabindex="0" aria-label="{label}" aria-describedby="help">
            {images}<span class="cross" hidden></span></div><output></output>{veg}
            <p>{frame['valid_fraction']:.2%} usable, {frame['cloud_fraction']:.2%} cloud</p>
            <code>{escape(frame['stac_id'])}</code></section>""")
    grid = frames[0]["grid"]
    width, height = grid["size"]
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8-sig")
    return Template(template).substitute(
        site=escape(case["case_id"]), controls=controls, legend=legend,
        grid=escape(f"{width} x {height} pixels, {grid['transform'][0]:g} m, {grid['crs']}"),
        columns="".join(columns), credit=escape(case["attribution"]),
    )


def package(folder):
    folder = folder.resolve()
    case = json.loads((folder / "previews.json").read_text(encoding="utf-8"))
    validate_sequence(case["frames"])
    hashes = {}
    for frame in case["frames"]:
        if case["overlays"][frame["role"]] != frame["cloud"]:
            raise ValueError("Cloud overlay belongs to a different frame")
        for layer in LAYERS + (("classification",) if "classification" in frame else ()):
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
    documents = {
        "case.json": (json.dumps(case, indent=2, allow_nan=False) + "\n").encode(),
        "index.html": review_page(case).encode(),
    }
    archive = folder.parent / (folder.name + ".zip")
    with NamedTemporaryFile(dir=folder.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with zipfile.ZipFile(pending, "w") as out:
            for name in [*documents, *sorted(hashes)]:
                data = documents[name] if name in documents else (folder / name).read_bytes()
                if name in hashes and hashlib.sha256(data).hexdigest() != hashes[name]:
                    raise ValueError(f"Asset changed during packaging: {name}")
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        for name, data in documents.items():
            (folder / name).write_bytes(data)
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(package(parser.parse_args().folder))
