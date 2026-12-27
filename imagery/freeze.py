"""Create and independently verify a versioned, reproducible imagery release."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .contract import asset_path
from .phase3 import SITES, digest, load

MANIFEST = "freeze.json"


def unique_names(names):
    seen = set()
    for name in names:
        asset_path(name)
        if name.casefold() in seen:
            raise ValueError(f"Duplicate or ambiguous asset {name}")
        seen.add(name.casefold())


def check_case(folder, item):
    site = folder.name
    for key, name in (("manifest", "case.json"), ("viewer", "index.html"), ("payload", "payload.json")):
        if item[key] != f"{site}/{name}":
            raise ValueError(f"Incorrect catalog path for {site}")
    report = load(folder / "review.json")
    case = load(folder / "case.json")
    payload = load(folder / "payload.json")
    hashes = report["sha256"]
    if not all(data["case_id"] == site for data in (report, case, payload)):
        raise ValueError("Case identity mismatch")
    if digest(folder / "payload.json") != item["payload_sha256"]:
        raise ValueError("Payload checksum mismatch")
    if case["layer_index"] != report["layer_index"] or case["layer_index"] != payload["layer_index"]:
        raise ValueError("Overlay indices disagree")
    for key in ("version", "raw_counts", "hectares", "metrics", "overlays", "source_manifest_sha256"):
        if case[key] != payload[key]:
            raise ValueError(f"Payload disagrees on {key}")
    if payload["evidence"]["bounds"] != report["bbox_wgs84"] or payload["evidence"]["grid"] != report["grid"]:
        raise ValueError("Payload footprint changed")
    if case["overlays"] != {"outline": "B/outline.png", "heatmap": "B/decline.png"}:
        raise ValueError("Unexpected primary overlays")

    def require(name, expected):
        asset_path(name)
        if name != expected or name not in hashes:
            raise ValueError(f"Invalid reference {name}, expected {expected}")

    for key in ("case.json", "index.html", "inspector.js", "cells.geojson", "outlines.json",
                "visibility.json", "ndvi.json"):
        require(key, key)
    for kind, filename in (("context", "context.geojson"), ("reference", "reference.json")):
        require(case[kind + "_path"], filename)
        if payload["evidence"][kind] != dict(path=filename, sha256=hashes[filename]):
            raise ValueError(f"Changed {kind} reference")
    require(report["cells"]["path"], "cells.geojson")
    for key, layer in report["spectral"].items():
        require(layer["path"], f"{key}.tif")

    for role, frame, enriched, day in zip("ABC", case["frames"], payload["frames"], item["dates"], strict=True):
        if frame["role"] != role or frame["acquired"] != day or frame["grid"] != report["grid"]:
            raise ValueError("Acquisition or grid mismatch")
        if any(enriched[k] != value for k, value in frame.items()):
            raise ValueError("Frame changed during enrichment")
        layer = case["layer_index"]["frames"][role]
        source = report["frames"][role]
        if source["stac_id"] != frame["stac_id"] or source["acquired"] != day or layer["acquired"] != day:
            raise ValueError("Overlay and source dates differ")
        require(frame["image"], f"{role}/image.png")
        require(frame["valid"], f"{role}/valid.png")
        require(layer["outline"], f"{role}/outline.png")
        require(report["outlines"][role]["png"], layer["outline"])
        require(report["outlines"][role]["geojson"], f"{role}/outline.geojson")
        assets = enriched["provenance"]["assets"]
        expected = {"image", "valid", "cloud", "shadow", "obscured", "usable", "other", "outline"}
        if role != "A" and layer["observed_pixels"] > 0:
            require(layer["heatmap"], f"{role}/decline.png")
            expected.add("heatmap")
        elif layer.get("heatmap") is not None or f"{role}/decline.png" in hashes:
            raise ValueError("Spurious heatmap")
        if set(assets) != expected:
            raise ValueError("Incomplete layer set")
        for key, record in assets.items():
            name = "decline" if key == "heatmap" else key
            require(record["path"], f"{role}/{name}.png")
            if record["sha256"] != hashes[record["path"]]:
                raise ValueError("Overlay checksum mismatch")
        for key, name in source["assets"].items():
            require(name, assets[key]["path"])
    unique_names([*hashes, "payload.json", "review.json"])
    return {**hashes, "payload.json": item["payload_sha256"], "review.json": digest(folder / "review.json")}


def inventory(root):
    paths = list(root.rglob("*"))
    if root.is_symlink() or any(p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) for p in paths):
        raise ValueError("Linked or external assets cannot be frozen")
    actual = {p.relative_to(root).as_posix(): p for p in paths if p.is_file()}
    unique_names(actual)
    catalog = load(root / "catalog.json")
    if set(catalog) != set(SITES):
        raise ValueError("Incomplete five-site catalog")
    files = {name: digest(root / name) for name in ("catalog.json", "index.html")}
    for site in SITES:
        for name, checksum in check_case(root / site, catalog[site]).items():
            files[f"{site}/{name}"] = checksum
    if set(actual) != set(files):
        raise ValueError("Missing or unlisted release asset")
    for name, path in actual.items():
        if digest(path) != files[name]:
            raise ValueError(f"Changed asset {name}")
    return dict(schema=1, sites=list(SITES), files=files)


def verify(archive, expected_sha256):
    """Check the external pin before reading any archived content."""
    if digest(archive) != expected_sha256:
        raise ValueError("Archive differs from the supplied SHA-256")
    with ZipFile(archive) as z:
        unique_names(z.namelist())
        manifest = json.loads(z.read(MANIFEST))
        files = manifest["files"]
        if manifest["schema"] != 1 or manifest["sites"] != list(SITES):
            raise ValueError("Unsupported release inventory")
        if set(z.namelist()) != {MANIFEST, *files} or MANIFEST in files:
            raise ValueError("Archive file list changed")
        for name, expected in files.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError(f"Corrupt archived file {name}")
        return manifest


def install(archive, expected_sha256, destination):
    """Stage only verified members and recheck all site references before publishing."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("Installation requires a new destination")
    manifest = verify(archive, expected_sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "cases"
        stage.mkdir()
        with ZipFile(archive) as source:
            for name, checksum in manifest["files"].items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.open(name) as reader, path.open("xb") as writer:
                    copyfileobj(reader, writer)
                if digest(path) != checksum:
                    raise ValueError(f"Installed bytes differ for {name}")
        if inventory(stage) != manifest:
            raise ValueError("Installed inventory differs from release")
        stage.rename(destination)
    return destination / "index.html"


def freeze(root, output):
    if output.exists() or output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a new directory outside the delivery")
    manifest = inventory(root)
    data = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    version = hashlib.sha256(data).hexdigest()[:16]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        archive = stage / f"demeter-{version}.zip"
        with ZipFile(archive, "w") as z:
            for name in [MANIFEST, *sorted(manifest["files"])]:
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, data if name == MANIFEST else (root / name).read_bytes(),
                           compress_type=ZIP_DEFLATED)
        checksum = digest(archive)
        verify(archive, checksum)
        (stage / MANIFEST).write_bytes(data)
        (stage / "SHA256SUMS").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
        stage.rename(output)
    return output / archive.name, checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("create")
    create.add_argument("root", type=Path)
    create.add_argument("output", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("sha256")
    restore = commands.add_parser("install")
    restore.add_argument("archive", type=Path)
    restore.add_argument("sha256")
    restore.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "create":
        print(*freeze(args.root, args.output))
    elif args.action == "install":
        print(install(args.archive, args.sha256, args.destination))
    else:
        print("Verified files", len(verify(args.archive, args.sha256)["files"]))
