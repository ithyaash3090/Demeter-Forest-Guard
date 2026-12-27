"""Publish one validated preview set and recover the previous set on I/O failure."""

import hashlib
import json
import re
from pathlib import Path
from shutil import copyfile

from PIL import Image

NAME = re.compile(r"[ABC]-\d{4}-\d\d-\d\d(?:-(?:cloud|outline|heatmap|persistent|below|obscured|fire))?\.png")


def inspect_assets(folder, index):
    """Decode every declared PNG before replacing any existing file."""
    hashes = {}
    size = None
    for frame in index["frames"]:
        for kind, name in frame["layers"].items():
            suffix = "" if kind == "image" else "-" + kind
            if (not NAME.fullmatch(name) or name in hashes
                    or name != f"{frame['role']}-{frame['acquired']}{suffix}.png"):
                raise ValueError(f"Unexpected preview name {name}")
            path = folder / name
            with Image.open(path) as image:
                image.load()
                size = size or image.size
                if image.format != "PNG" or image.n_frames != 1 or image.size != size:
                    raise ValueError(f"Misaligned or invalid preview {name}")
                indexed_alpha = image.mode == "P" and "transparency" in image.info
                if kind != "image" and image.mode != "RGBA" and not indexed_alpha:
                    raise ValueError(f"Expected transparent overlay {name}")
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def publish(pending: Path, folder: Path, index: dict):
    hashes = inspect_assets(pending, index)
    if set(hashes) != {path.name for path in pending.glob("*.png")}:
        raise ValueError("Unindexed preview in staging area")
    # A catalogue refresh must retain the original SCL mask digests from stage_brazil.
    for frame in index["frames"]:
        name = f"{frame['role']}-{frame['acquired']}-valid.png"
        expected = index.get("sha256", {}).get(name)
        if expected is not None:
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Stale archived validity mask {name}")
            hashes[name] = expected
    index["sha256"] = hashes
    manifest = "previews.json"
    (pending / manifest).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    # Sweep only the generated namespace, including orphans from older builds.
    obsolete = {p.name for p in folder.iterdir() if NAME.fullmatch(p.name)} - hashes.keys()
    backup = pending / "previous"
    backup.mkdir()
    order = [*sorted(name for name in hashes if NAME.fullmatch(name)), *sorted(obsolete), manifest]
    for name in order:
        target = folder / name
        if target.is_symlink():
            raise ValueError("Refusing linked preview")
        if target.exists():
            copyfile(target, backup / name)
    changed = []
    try:
        for name in order:
            if name in obsolete:
                (folder / name).unlink()
            else:
                (pending / name).replace(folder / name)
            changed.append(name)
    except OSError:
        for name in reversed(changed):
            saved = backup / name
            if saved.exists():
                saved.replace(folder / name)
            else:
                (folder / name).unlink(missing_ok=True)
        raise
