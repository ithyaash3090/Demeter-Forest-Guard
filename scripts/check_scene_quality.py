"""Compare the built review UI with local Sentinel-2 classification rasters.

Run python -m scripts.check_scene_quality --datasets datasets after staging
and building. The temporary API uses simulated reviews. No writes to live data.
"""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

from scripts.stage_frontend_previews import SITES, hotspot_previews, sentinel_previews


def percent(count, total):
    if not 0 <= count <= total or total <= 0:
        raise ValueError("Invalid scene pixel counts")
    if 0 < count * 1000 < total:
        return "<0.1%"
    if 999 * total < count * 1000 < 1000 * total:
        return ">99.9%"
    value = (Decimal(100 * count) / total).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{value:f}".removesuffix(".0") + "%"


def expected_scene(path):
    """Read raw SCL with nearest-neighbour resampling, independent of the staged PNGs."""
    hotspot = path.name in ("visual_preview.png", "visual_rgb.tif")
    rgb = path.with_name("visual_rgb.tif" if hotspot else path.name.replace("_RGB.png", "_10m.tif"))
    scl = path.with_name("SCL.tif" if hotspot else path.name.replace("_RGB.png", "_SCL.tif"))
    with rasterio.open(rgb) as src, rasterio.open(scl) as classes:
        if src.bounds != classes.bounds or src.crs != classes.crs or not src.crs:
            raise ValueError("Source rasters have different footprints")
        values = classes.read(1, out_shape=src.shape, masked=True,
                              resampling=rasterio.enums.Resampling.nearest).filled(0)
        if values.min() < 0 or values.max() > 11:
            raise ValueError("Unknown scene class")
        counts = np.bincount(values.ravel(), minlength=12)
        usable = int(counts[4:8].sum())
        cloud = int(counts[8:11].sum())
        area = "Unavailable"
        code = src.crs.to_epsg() or 0
        t = src.transform
        north_up_10m = (t.a, t.b, t.d, t.e) == (10, 0, 0, -10)
        if (32601 <= code <= 32660 or 32701 <= code <= 32760) and north_up_10m:
            area = f"{usable * abs(src.transform.determinant) / 10000:.2f} ha"
        return {"Usable pixels": percent(usable, values.size),
                "Cloud cover": percent(cloud, values.size), "Usable image footprint": area}


def check(page, datasets):
    from playwright.sync_api import expect

    sources = {}
    for name, loader in (("july_256", hotspot_previews), ("brazil_hackathon", hotspot_previews),
                         ("Sentinel-2", sentinel_previews)):
        folder = datasets / name
        if (folder / ("manifest.csv" if name == "Sentinel-2" else "manifest.json")).exists():
            sources.update(loader(folder))
    results = []
    for site, data in json.loads(SITES.read_text(encoding="utf-8")).items():
        page.goto(f"/?case={site}")
        panel = page.get_by_role("region", name="Image inspection")
        for index, frame in enumerate(data["frames"]):
            day, path, _ = sources[site, frame["stac_id"]]
            if day != frame["acquired"]:
                raise ValueError(f"Index date differs from source at {site}")
            panel.get_by_role("radio").nth(index).check()
            expect(panel.locator("time").nth(index)).to_have_attribute("datetime", day)
            expected = f"/evidence/{site}/{frame['role']}-{day}.png"
            expect(panel.locator(".preview-stack img:not(.preview-overlay)")).to_have_attribute("src", expected)
            fields = expected_scene(path)
            expect(panel.locator(".scene-quality")).to_be_hidden()
            panel.locator(".layer-options summary").click()
            expect(panel.locator(".scene-quality")).to_be_visible()
            for label, value in fields.items():
                term = panel.locator("dt").filter(has_text=label)
                expect(term.locator("..").locator("dd")).to_have_text(value)
            results.append({"site": site, "role": frame["role"], "date": day, **fields})
    return results


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    from scripts.check_review import serve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    with TemporaryDirectory() as temp, serve(Path(temp)) as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            print(json.dumps(check(browser.new_page(base_url=url), args.datasets), indent=2))
        finally:
            browser.close()
