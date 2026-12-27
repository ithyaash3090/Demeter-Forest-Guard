"""Build an isolated comparison page after the five walkthrough sites pass replay."""

import argparse
import json
import re
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.stage_frontend_previews import OUTPUT, hotspot_previews, stage_site
from .layer_replay import replay, replay_site
from .phase3 import SITES, digest, load, save

EXTRA = {"para_hotspot_north": "Northern Pará", "para_hotspot_itaituba": "Itaituba"}
LABELS = dict(cloud="Cloud", outline="Outline", heatmap="RGB difference", persistent="Persistent",
              below="Below threshold", obscured="Obscured")


def check_primary(results):
    if set(results) != set(SITES):
        raise ValueError("Five primary cases required")
    for site, result in results.items():
        for role, frame in zip("ABC", result["frames"], strict=True):
            available = set(frame["overlays"])
            expected = role != "A" and not (site == "para_hotspot_xingu" and role == "C")
            if (frame["role"] != role or frame["offset_row_col"] != [0, 0] or "cloud" not in available
                    or any((layer in available) != expected for layer in ("outline", "heatmap"))):
                raise ValueError(f"Unexpected primary layer at {site}/{role}")
        summary = result["followup"]
        if site == "para_hotspot_xingu":
            if summary["state"] != "needs_clearer_imagery" or summary["visible"] != 0:
                raise ValueError("Expected the obscured Xingu follow-up")
        elif summary["state"] not in ("open_review", "eligible"):
            raise ValueError(f"Unexpected visibility hold at {site}")


def series(site):
    frames = []
    for role, key in zip("ABC", ("A_before", "B_alert", "C_clear")):
        obs = site["observations"].get(key)
        if not obs:
            raise ValueError(f"Missing {key}")
        stamp = datetime.fromisoformat(obs["datetime"])
        date = stamp.date().isoformat()
        scene = obs["stac_id"]
        if (stamp.utcoffset() != timedelta(0) or (frames and date <= frames[-1]["acquired"])
                or not re.fullmatch(rf"S2[A-Z]_\d{{2}}[A-Z]{{3}}_{stamp:%Y%m%d}_\d+_L2A", scene)):
            raise ValueError("Unexpected acquisition sequence")
        frames.append(dict(role=role, stac_id=scene, acquired=date, acquired_utc=obs["datetime"]))
    return dict(case_id=site["site_id"], frames=frames)


def comparison(site, manifest):
    cards = []
    for frame in manifest["frames"]:
        role, layers = frame["role"], frame["layers"]
        controls, images, rules = [], [], []
        for key, label in LABELS.items():
            if key not in layers:
                continue
            identity = f"{site}-{role}-{key}"
            controls.append(f'<label><input type="checkbox" id="{identity}"> {label}</label>')
            images.append(f'<img class="{key}" src="{site}/{layers[key]}" alt="{label}">')
            rules.append(f'figure:has(#{identity}:checked) .{key} {{display:block}}')
        cards.append(f"""<figure><style>{''.join(rules)}</style>
            <h3>{role} · {frame['acquired']}</h3>
            <div class="stack"><img src="{site}/{layers['image']}" alt="RGB {role}">{''.join(images)}</div>
            <figcaption>{frame['usable_fraction']:.2%} usable · {frame['cloud_fraction']:.2%} cloud
            <div>{''.join(controls)}</div><small>{escape(frame['stac_id'])}</small></figcaption></figure>""")
    counts = manifest["frames"][2]["followup"]
    state = counts["state"].replace("_", " ")
    return f"""<section><h2>{EXTRA[site]}</h2>
        <p>Imagery status · {state} &nbsp; | &nbsp; {counts['flagged']:,} initial flags ·
        {counts['visible']:,} visible at C · {counts['persistent']:,} still above threshold</p>
        <div class="row">{''.join(cards)}</div></section>"""


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demeter · Pará comparisons</title>
<style>
body{font:1rem/1.5 system-ui;background:#f3f6f0;color:#183b32;margin:3vw auto;padding:0 4vw;max-width:1500px}
h1,h2,h3{line-height:1.2;margin:.5em 0} h2{margin-top:1.5em} figure{margin:0;padding:1rem;background:white;border-radius:12px}
.row{display:grid;gap:1rem;grid-template-columns:repeat(3,minmax(0,1fr))}
.stack{position:relative} img{display:block;width:100%} img+img{display:none;position:absolute;inset:0}
label{display:inline-block;padding:.4rem .6rem .4rem 0;cursor:pointer} input{accent-color:#12634d}
figcaption,footer{margin-top:1rem} small{overflow-wrap:anywhere;color:#486156}
@media(max-width:850px){.row{grid-template-columns:1fr}}
</style><main><h1>Pará · Three dates in view</h1>
<p>Optional evidence only. Select layers beneath each image. B and C compare against A.
RGB differences can reflect season or cloud. They cannot establish forest loss or illegality.</p>"""


def build(datasets, primary, output):
    if output.exists():
        raise ValueError("Choose a new output folder")
    results = replay(primary, datasets)
    check_primary(results)
    root = datasets / "brazil_hackathon"
    rows = load(root / "manifest.json")["sites"]
    candidates = hotspot_previews(root)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "comparison"
        sections, records = [], {}
        for site in EXTRA:
            row, = [item for item in rows if item["site_id"] == site]
            index = series(row)
            stage_site(site, index, candidates, staging, overlays=True)
            folder = staging / site
            verification = replay_site(folder, index, candidates, None)
            manifest = load(folder / "previews.json")
            sections.append(comparison(site, manifest))
            records[site] = dict(verification=verification, crs=row["crs"], bbox_wgs84=row["bbox_wgs84"],
                                 sha256={p.name: digest(p) for p in sorted(folder.iterdir())})
        page = PAGE + "".join(sections) + """
        <footer>Contains modified Copernicus Sentinel data 2025, 2026 ·
        <a href="inventory.json">Verification record</a></footer></main></html>"""
        (staging / "index.html").write_text(page, encoding="utf-8")
        save(staging / "inventory.json", dict(primary=results, extra=records))
        staging.rename(output)
    return output / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--primary", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=Path("build/phase6/para"))
    args = parser.parse_args()
    print(build(args.datasets, args.primary, args.output))
