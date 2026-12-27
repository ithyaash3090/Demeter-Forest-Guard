"""Compare browser captures with a clean composition of the staged Sentinel-2 layers."""

import argparse
import base64
import hashlib
import json
import math
from datetime import date
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .phase3 import SITES, load


def checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return data


def inventory(site, rows, manifest):
    if manifest["case_id"] != site:
        raise ValueError(f"Wrong reference for {site}")
    expected = {}
    for role, frame in zip("ABC", manifest["frames"], strict=True):
        if frame["role"] != role or not {"image", "cloud"} <= frame["layers"].keys():
            raise ValueError("Missing frame or required layer")
        if date.fromisoformat(frame["acquired"]).isoformat() != frame["acquired"]:
            raise ValueError("Invalid ISO acquisition date")
        for kind, name in frame["layers"].items():
            if not kind.isalpha() or not kind.isascii():
                raise ValueError("Invalid layer name")
            stem = f"{role}-{frame['acquired']}"
            suffix = "" if kind == "image" else "-" + kind
            if name != stem + suffix + ".png" or Path(name).name != name or "\\" in name:
                raise ValueError("Unexpected asset path")
            expected[name] = (role, frame["acquired"], kind, frame["layers"]["image"])
    if len(rows) != len(expected) or {r["file"] for r in rows} != set(expected):
        raise ValueError(f"Incomplete or duplicate capture in {site}")
    for row in rows:
        role, day, layer, rgb = expected[row["file"]]
        if (row["role"], row["date"], row["layer"]) != (role, day, layer):
            raise ValueError(f"Capture identity changed in {site}")
        yield row, rgb


def reference_render(page, box, layers):
    """Match subpixel placement, with no application CSS, network or review data."""
    x, y, width, height = (box[k] for k in ("x", "y", "width", "height"))
    if not all(math.isfinite(n) for n in (x, y, width, height)) or not (
            32 <= width <= 2048 and 32 <= height <= 2048 and abs(width - height) <= 0.25):
        raise ValueError("Invalid square tile geometry")
    # A scroll can leave a fraction of one CSS pixel outside the viewport.
    if not -1 < x <= 2048 or not -1 < y <= 2048:
        raise ValueError("Capture lies outside the supported viewport")
    scroll = box["scroll"]
    if not 0 <= scroll <= 100000:
        raise ValueError("Invalid capture scroll position")
    style = f"position:absolute;left:{x}px;top:{y + scroll}px;width:{width}px;overflow:hidden;border-radius:12px"
    parts = [f'<div style="{style}">']
    for index, data in enumerate(layers):
        png = base64.b64encode(data).decode("ascii")
        placement = "position:absolute;inset:0;" if index else ""
        parts.append(f'<img style="display:block;width:100%;{placement}" src="data:image/png;base64,{png}">')
    page.set_content(f'<!doctype html><body style="height:{scroll + 1200}px">' + "".join(parts) + "</div>")
    page.evaluate("offset => window.scrollTo(0, offset)", scroll)
    page.locator("img").evaluate_all("images => Promise.all(images.map(img => img.decode()))")
    return page.locator("div").screenshot(scale="css")


def compare(expected, actual):
    """Ignore only the rounded frame corners and the outer subpixel crop."""
    def read(data):
        with Image.open(BytesIO(data)) as img:
            if img.format != "PNG" or min(img.size) < 32 or max(img.size) > 2050:
                raise ValueError("Invalid screenshot")
            return np.asarray(img.convert("RGB"), dtype=np.int16)

    a, b = read(expected), read(actual)
    if a.shape != b.shape:
        raise ValueError("Rendered dimensions differ")
    diff = np.abs(a - b).max(axis=2)
    y, x = np.indices(diff.shape)
    inset_x = np.minimum(x, diff.shape[1] - 1 - x)
    inset_y = np.minimum(y, diff.shape[0] - 1 - y)
    region = (inset_x >= 1) & (inset_y >= 1) & ((inset_x >= 13) | (inset_y >= 13))
    changed = (diff > 2) & region
    ys, xs = np.nonzero(changed)
    bounds = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if xs.size else None
    return dict(compared=int(region.sum()), changed=int(changed.sum()),
                peak=int(diff[region].max()), bounds=bounds,
                mean=float(diff[region].mean()))


def gallery(report):
    head = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demeter · Imagery inspection</title>
<style>
body{max-width:1120px;margin:auto;padding:4%;font:16px/1.5 system-ui;color:#193d36;background:#f4f6f1}
h1,h2{line-height:1.1}a{color:inherit}summary{cursor:pointer;font-weight:600;padding:.7rem}
details{background:white;border-bottom:1px solid #ccd7cf}section{display:grid;grid-template-columns:1fr 1fr;gap:2%}
figure{margin:0;padding:3%}img{width:100%;display:block}figcaption{margin:.35rem 0}
.bad{color:#962d18;background:#fff2e8}small{letter-spacing:.1em}nav a{margin-right:1rem}
body{overflow-wrap:anywhere}figure{min-width:0}nav{display:flex;flex-wrap:wrap;gap:.5rem}
@media(max-width:520px){section{grid-template-columns:1fr;gap:0}}
</style><small>DEMETER / IMAGE REVIEW</small><h1>Five-site visual audit</h1>"""
    parts = [head, f"<p>{escape(report['origin'])} · {escape(report['browser'])} · {report['width']} px</p>",
             f"<p>{report['passed']} of {report['total']} comparisons passed. "
             "Physical-device review and reviewer approval are separate.</p>",
             "<p>Matching pixels may differ by up to two levels per RGB channel. "
             "The test excludes the outer edge and rounded corners. Bounds are in screenshot pixels.</p>",
             "<p>Expand a layer to compare it with its reference. Select either image for full size.</p>",
             "<nav>" + "".join(f'<a href="#{s}">{s}</a>' for s in SITES) + "</nav>"]
    for site in SITES:
        parts.append(f'<h2 id="{site}">{site}</h2>')
        for row in report["cases"][site]:
            failures = row["changed"]
            state = 'open class="bad"' if failures else ""
            parts.append(f'<details {state}><summary>{escape(row["date"])} · {escape(row["layer"])}'
                         f' · {failures:,} mismatched pixels</summary>')
            if failures:
                parts.append(f'<p>Peak channel difference {row["peak"]} of 255. '
                             f'Affected bounds {row["bounds"]}. Review before sign-off.</p>')
            parts.append("<section>")
            for kind, title in (("reference", "Clean composition"), ("capture", "Review screen")):
                path = f'{site}/{kind}-{escape(row["file"])}'
                parts.append(f'<figure><a href="{path}"><img alt="{title}" loading="lazy" src="{path}"></a>'
                             f'<figcaption>{title}</figcaption></figure>')
            parts.append("</section></details>")
    return "".join(parts) + "<p>Contains modified Copernicus Sentinel data, 2023–2026.</p></html>"


def audit(capture, source, output):
    from playwright.sync_api import sync_playwright

    log = load(capture / "audit.json")
    if log["schema"] != 1 or set(log["cases"]) != set(SITES) or type(log["width"]) is not int:
        raise ValueError("Expected one complete five-site capture")
    if not 320 <= log["width"] <= 2048:
        raise ValueError("Unsupported viewport width")
    if log["browser"] not in ("chromium", "webkit", "firefox"):
        raise ValueError("Unsupported rendering engine")
    if output.exists() or any(output.resolve().is_relative_to(p.resolve()) for p in (capture, source)):
        raise ValueError("Choose a fresh directory outside the inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(origin=log["origin"], browser=log["browser"], width=log["width"], captured=log["captured"],
                  cases={}, passed=0, total=0, reviewer_signoff="pending")
    with TemporaryDirectory(dir=output.parent) as tmp, sync_playwright() as pw:
        stage = Path(tmp) / "review"
        browser = getattr(pw, log["browser"]).launch()
        try:
            if browser.version != log["version"]:
                raise ValueError("Match the browser version used to capture the review")
            page = browser.new_page(viewport={"width": log["width"], "height": 844}, offline=True)
            for site in SITES:
                folder = stage / site
                folder.mkdir(parents=True)
                staged = source / site
                rows = log["cases"][site]
                records = report["cases"][site] = []
                for row, rgb in inventory(site, rows, load(staged / "previews.json")):
                    name = row["file"]
                    rendered = checked_bytes(capture / site / name, row["render_sha256"])
                    asset = checked_bytes(staged / name, row["sha256"])
                    layers = [asset] if name == rgb else [(staged / rgb).read_bytes(), asset]
                    reference = reference_render(page, row["box"], layers)
                    result = compare(reference, rendered)
                    records.append(dict(file=name, date=row["date"], layer=row["layer"], **result))
                    report["total"] += 1
                    report["passed"] += int(result["changed"] == 0)
                    (folder / f"capture-{name}").write_bytes(rendered)
                    (folder / f"reference-{name}").write_bytes(reference)
        finally:
            browser.close()
        (stage / "index.html").write_text(gallery(report), encoding="utf-8")
        (stage / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.capture, args.reference, args.output)
    print(result["passed"], "of", result["total"], "renderings matched")
    if result["passed"] != result["total"]:
        raise SystemExit(1)
