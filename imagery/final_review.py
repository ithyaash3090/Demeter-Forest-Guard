"""Reconcile external, browser and geospatial evidence for a single release."""

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.check_device_layers import validate_series
from scripts.stage_frontend_previews import OUTPUT, SITES as INDEX
from .layer_replay import replay
from .phase3 import SITES, load, digest
from .provenance_report import report
from .tumucumaque import audit

HOST = "https://demeter-forest-guard.vercel.app"
CREDIT = "Contains modified Copernicus Sentinel data"


def check_run(public, ui, external, now):
    for evidence, field in ((public, "captured"), (ui, "captured"), (external, "checked")):
        when = datetime.fromisoformat(evidence[field])
        if (evidence["origin"] != HOST or when.utcoffset() != timedelta(0)
                or not timedelta(0) <= now - when <= timedelta(hours=2)):
            raise ValueError("Wrong deployment or stale audit")
    if (public["differences"] or set(public["cases"]) != set(SITES)
            or external["images"] != 54 or external["sites"] != 5
            or external["credit"] != CREDIT or external["runner"] != "Linux"
            or not str(external["run"]).isdigit()):
        raise ValueError("Missing external run or divergent release")
    if not {"390", "1280"} <= ui["views"].keys():
        raise ValueError("Both rehearsal widths are required")
    for width in ("390", "1280"):
        if set(ui["views"][width]) != set(SITES):
            raise ValueError("Incomplete rehearsal")


def verify_browser(folder, site, frames, rows, hashes):
    if len(rows) != 4 or rows[0] != rows[-1]:
        raise ValueError("Baseline was not restored")
    comparisons = []
    for frame, row in zip(frames, rows[:3], strict=True):
        role, day = frame["role"], frame["acquired"]
        layers = frame["layers"]
        if (row["role"] != role or row["date"] != day or row["credit"] != f"{CREDIT} · {day[:4]}"
                or row["rgb"] != hashes[layers["image"]]):
            raise ValueError(f"Wrong date, image or attribution at {site}/{role}")
        if "heatmap" not in layers:
            if "heatmap" in row or "contrast" in row:
                raise ValueError("Unexpected heatmap on unavailable comparison")
            continue
        if row["heatmap"] != hashes[layers["heatmap"]]:
            raise ValueError("Browser loaded a different heatmap")
        captures = []
        for kind in ("rgb", "heatmap"):
            with Image.open(folder / f"{site}-{role}-{kind}.png") as img:
                captures.append(np.array(img.convert("RGB"), dtype=np.int16))
        if captures[0].shape != captures[1].shape or min(captures[0].shape[:2]) < 128:
            raise ValueError("Invalid screenshot pair")
        delta = np.abs(captures[0] - captures[1]).max(axis=2)
        stats = dict(visible=int((delta >= 12).sum()), pixels=int(delta.size), peak=int(delta.max()))
        if stats != row["contrast"] or stats["visible"] * 1000 < stats["pixels"]:
            raise ValueError("Heatmap screenshot does not support rehearsal result")
        comparisons.append(stats["visible"] / stats["pixels"])
    return comparisons


def review(live, browser, receipt, datasets, staged):
    public = load(live / "public.json")
    ui = load(browser / "rehearsal.json")
    external = load(receipt)
    now = datetime.now(timezone.utc)
    check_run(public, ui, external, now)
    index = load(INDEX)
    sources = report(datasets)
    pixels, visibility = {}, []
    for site in SITES:
        manifest = load(live / site / "previews.json")
        local = load(staged / site / "previews.json")
        validate_series(site, index[site]["frames"], manifest, local)
        hashes = {}
        for frame in manifest["frames"]:
            for name in frame["layers"].values():
                path = live / site / name
                hashes[name] = digest(path)
                if hashes[name] != public["cases"][site][name]["sha256"]:
                    raise ValueError("Downloaded release changed after capture")
                with Image.open(path) as hosted, Image.open(staged / site / name) as reference:
                    samples = hosted.convert("RGBA").tobytes()
                    if hosted.size != reference.size or samples != reference.convert("RGBA").tobytes():
                        raise ValueError(f"Staging mismatch at {site}/{name}")
                    pixels[f"{site}/{name}"] = hashlib.sha256(samples).hexdigest()
        for width in ("390", "1280"):
            visibility.extend(verify_browser(browser / width, site, manifest["frames"],
                                             ui["views"][width][site], hashes))
    fingerprint = hashlib.sha256(json.dumps(pixels, sort_keys=True).encode()).hexdigest()
    if fingerprint != external["pixels"] or len(pixels) != 54 or len(visibility) != 18:
        raise ValueError("External verification differs from rehearsal")
    layers = replay(live, datasets)
    history = audit(datasets / "brazil_hackathon")
    summary = layers["tumucumaque_pa"]["followup"]
    counts = history["counts"]
    if (summary["usable_ab"] != counts["usable_ab"]
            or any(summary[k] != counts[group]["total"] for k, group in
                   (("flagged", "flags"), ("visible", "visible"), ("persistent", "persistent")))
            or layers["para_hotspot_xingu"]["followup"]["state"] != "needs_clearer_imagery"):
        raise ValueError("Independent counts or imagery hold disagree")
    return dict(status="Verified for the five-site imagery walkthrough", verified=now.isoformat(),
                origin=HOST, external=external, rendered_heatmaps=len(visibility),
                minimum_visible_fraction=min(visibility), sources=sources, replay=layers, historical=history,
                evidence=dict(public=digest(live / "public.json"), browser=digest(browser / "rehearsal.json"),
                              external=digest(receipt)),
                limits="External Linux host and two Chromium widths. No physical handset or legal determination.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("live", "browser", "receipt"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--staged", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(review(args.live, args.browser, args.receipt, args.datasets, args.staged),
                     indent=2, allow_nan=False))
