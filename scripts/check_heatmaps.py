"""Independent pixel and browser check for the staged Sentinel-2 comparisons."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from scripts.predict_sites import inputs_for
from scripts.stage_frontend_previews import SITES, sentinel_previews, hotspot_previews


def verify_pixels(site, meta, sources, root):
    manifest, rgb, valid, _ = inputs_for(site, meta, sources, root)
    pairs = []
    masks = []
    for i, frame in enumerate(manifest["frames"][1:], 1):
        support = valid[0] & valid[i]
        # Independent squared Euclidean threshold, using signed channels without uint8 wrap.
        delta = rgb[0].astype(np.int32) - rgb[i]
        distance = np.sum(delta * delta, axis=2)
        mask = support & (4 * distance >= 3 * 255**2)
        masks.append(mask)
        count = int(mask.sum()) if support.any() else None
        assert frame["comparison"] == dict(total=mask.size, usable=int(support.sum()), flagged=count), site
        assert frame["pixel_area_m2"] == 100, site
        if count is None:
            assert "heatmap" not in frame["layers"]
        else:
            with Image.open(root / site / frame["layers"]["heatmap"]) as heat:
                rgba = np.asarray(heat.convert("RGBA"))
            assert rgba.shape == (*support.shape, 4) and not rgba[~support, 3].any(), site
            score = np.round(np.sqrt(distance / (3 * 255**2)), 6)
            alpha = np.where(support, np.minimum(295 * np.sqrt(score), 220), 0).astype(np.uint8)
            np.testing.assert_array_equal(rgba[..., 3], alpha, err_msg=site)
        pairs.append(count)
    assert manifest["frames"][2]["followup"]["persistent"] == int((masks[0] & masks[1]).sum())
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    paths = sentinel_previews(args.datasets / "Sentinel-2") | hotspot_previews(args.datasets / "brazil_hackathon")
    sites = json.loads(SITES.read_text(encoding="utf8"))
    sources = {site: {f["stac_id"]: paths[site, f["stac_id"]] for f in meta["frames"]}
               for site, meta in sites.items()}
    sites.update(json.loads(SITES.with_name("additional.json").read_text(encoding="utf8")))
    root = SITES.parents[1] / "dist/evidence"
    counts = {key: verify_pixels(key, meta, sources, root) for key, meta in sites.items()}
    print("Verified source pixels and area counts", len(counts), flush=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(base_url=args.url, viewport={"width": 1280, "height": 850})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(args.url + "/")
                   and r.request.method == "GET" else r.abort())
        page.goto("/", wait_until="domcontentloaded")
        panel = page.locator(".image-inspection")
        model = (root / "model-results.json").is_file()
        if model:
            from scripts.model_masks import check_run, verify_site
            index = json.loads((root / "model-results.json").read_text(encoding="utf8"))
            check_run(index, sites)
        checked = 0
        for site, pairs in counts.items():
            page.locator(".case-list").get_by_role("button", name=re.compile(rf"^{site} ")).click()
            expect(panel.locator(".gallery-card img")).to_have_count(3)
            if model:
                entry = index["sites"][site]
                verify_site(root / site, sites[site], entry)
                stats = entry["counts"]
                expected = [f"{stats[key] / 100:.2f} ha" if stats[support] else "No coverage"
                            for key, support in (("flagged", "usable_ab"), ("changed_ac", "usable_ac"))]
                expect(panel.locator(".priority-pairs strong")).to_have_text(expected)
            for role, count in zip("BC", pairs, strict=True):
                panel.get_by_role("radio").nth(1 if role == "B" else 2).check()
                expect(panel.get_by_alt_text("Heatmap", exact=True)).to_have_count(0)
                if count is None:
                    expect(panel.get_by_role("button", name=f"View change heatmap ({role})")).to_be_disabled()
                    if model:
                        assert stats["usable_a" + role.lower()] == 0, site
                        continue
                    expect(panel.get_by_text("No joint coverage", exact=False)).to_be_visible()
                    expect(panel.get_by_alt_text("Heatmap", exact=True)).to_have_count(0)
                    continue
                panel.get_by_role("button", name=f"View change heatmap ({role})").click()
                overlay = panel.get_by_alt_text("Heatmap", exact=True)
                expect(overlay).to_be_visible()
                overlay.evaluate("image => image.decode()")
                assert overlay.bounding_box() == panel.locator(".preview-stack img").first.bounding_box()
                panel.get_by_role("button", name=f"Hide change heatmap ({role})").click()
                expect(overlay).to_have_count(0)
                if not model:
                    expect(panel.locator(".priority-pairs, .change-result")).to_have_count(0)
                    expect(panel.get_by_text("Siamese U-Net unavailable")).to_be_visible()
                    expect(panel.locator(".scene-quality")).to_be_hidden()
                    expect(panel.locator(".pair-area strong")).to_have_text(f"{count/100:.2f} ha ({count:,} px)")
                checked += 1
            if checked % 20 < 2:
                print(site, checked, flush=True)
        assert not errors, errors
        print(f"PASS {checked} usable heatmaps across {len(counts)} sites")
        browser.close()


if __name__ == "__main__":
    main()
