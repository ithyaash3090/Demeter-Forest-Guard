"""Read-only browser audit of every case in a hosted RGB-only release."""

import asyncio
import csv
import json
import re

from scripts.check_catalogue import TEAM
from scripts.check_scene_quality import percent
from scripts.serve_review import DIST

HEADERS = ("Site", "Image", "Acquisition date", "Usable pixels", "Cloud cover",
           "Usable image footprint", "RGB change from A (not confirmed loss)", "Siamese U-Net prediction")
FIELDS = ("role", "acquired", "stac_id", "usable_fraction", "cloud_fraction",
          "usable_hectares", "pixel_area_m2", "comparison")


def coverage_rows(site, frames, remote):
    """Reject outdated scene metadata and keep unknown, zero and baseline distinct."""
    if [f["role"] for f in frames] != list("ABC"):
        raise ValueError(f"Expected three ordered acquisitions for {site}")
    total = frames[1]["comparison"]["total"]
    rows = []
    for frame, deployed in zip(frames, remote, strict=True):
        role = frame["role"]
        if any(frame.get(k) != deployed.get(k) for k in FIELDS):
            raise ValueError(f"Deployed measurement differs for {site}/{role}")
        if frame.get("pixel_area_m2") != 100 or total <= 0:
            raise ValueError(f"Unverified grid for {site}/{role}")
        usable = round(frame["usable_fraction"] * total)
        if frame["usable_hectares"] != usable / 100:
            raise ValueError(f"Inconsistent footprint for {site}/{role}")
        cloud = round(frame["cloud_fraction"] * total)
        change = "Baseline"
        if role != "A":
            pair = frame["comparison"]
            count, support = pair["flagged"], pair["usable"]
            if (pair["total"] != total or type(support) is not int or not 0 <= support <= usable
                    or (support == 0 and count is not None)
                    or (support > 0 and (type(count) is not int or not 0 <= count <= support))):
                raise ValueError(f"Inconsistent change counts for {site}/{role}")
            change = "Unknown" if count is None else f"{count / 100:.2f} ha"
        rows.append((site, role, frame["acquired"], percent(usable, total), percent(cloud, total),
                     f"{usable / 100:.2f} ha", change, "Unavailable"))
    return rows


async def check_case(page, site):
    from playwright.async_api import expect

    folder = DIST / "evidence" / site
    frames = json.loads((folder / "previews.json").read_text(encoding="utf8"))["frames"]
    panel = page.locator(".image-inspection")
    async with page.expect_response(f"{TEAM}/evidence/{site}/previews.json") as pending:
        await page.locator(".case-list").get_by_role("button", name=re.compile(rf"^{re.escape(site)} ")).click()
    response = await pending.value
    remote = await response.json()
    if not response.ok or remote["case_id"] != site:
        raise ValueError(f"Unexpected case response for {site}")
    rows = coverage_rows(site, frames, remote["frames"])
    await expect(panel.locator(".rgb-overview strong")).to_have_text(
        ["No coverage" if row[6] == "Unknown" else row[6] for row in rows[1:]])
    await expect(panel.locator(".priority-pairs, .change-result")).to_have_count(0)
    await expect(panel.get_by_text("Siamese U-Net unavailable")).to_be_visible()
    await expect(page.get_by_role("region", name="Decision history")).to_be_visible()
    for fmt in ("HTML", "JSON"):
        await expect(page.get_by_role("button", name=f"Download {fmt}")).to_be_enabled()

    for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
        role = frame["role"]
        await panel.locator(".gallery-card input").nth(i).check()
        image = panel.locator(".preview-stack img").first
        await expect(image).to_have_attribute("src", f"/evidence/{site}/{frame['layers']['image']}")
        await image.evaluate("img => img.decode()")
        await expect(panel.locator(".scene-quality")).to_be_hidden()
        overlay = panel.get_by_alt_text("Heatmap", exact=True)
        await expect(overlay).to_have_count(0)
        summary = panel.locator(".layer-options summary")
        await summary.click()
        await expect(panel.locator(".scene-quality dd")).to_have_text(list(row[3:6]))
        await summary.click()
        if role == "A":
            continue
        button = panel.get_by_role("button", name=f"View change heatmap ({role})")
        count = frame["comparison"]["flagged"]
        if count is None:
            await expect(button).to_be_disabled()
            await expect(panel.get_by_text("No joint coverage", exact=False)).to_be_visible()
            continue
        await expect(panel.locator(".pair-area strong")).to_have_text(f"{row[6]} ({count:,} px)")
        await button.click()
        await expect(overlay).to_be_visible()
        await overlay.evaluate("img => img.decode()")
        await expect(overlay).to_have_attribute("src", f"/evidence/{site}/{frame['layers']['heatmap']}")
        if await overlay.bounding_box() != await image.bounding_box():
            raise ValueError(f"Misaligned heatmap for {site}/{role}")
        await panel.get_by_role("button", name=f"Hide change heatmap ({role})").click()
        await expect(overlay).to_have_count(0)
    print(f"PASS {site} | three scenes, coverage and RGB comparisons", flush=True)
    return rows


async def audit_catalogue(ids, session, revision, output):
    from playwright.async_api import async_playwright, expect

    async def read_only(route):
        if route.request.url.startswith(TEAM + "/") and route.request.method == "GET":
            await route.continue_()
        else:
            await route.abort()

    results = {}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        try:
            context = await browser.new_context(base_url=TEAM, storage_state=session, service_workers="block")
            context.set_default_timeout(15000)
            await context.route("**/*", read_only)

            async def worker(batch):
                page = await context.new_page()
                await page.goto("/", wait_until="domcontentloaded")
                stamp = page.locator('meta[name="demeter-deployment"]')
                await expect(stamp).to_have_attribute("data-model", "none")
                if revision:
                    await expect(stamp).to_have_attribute("data-revision", revision)
                for site in batch:
                    results[site] = await check_case(page, site)

            await asyncio.gather(*(worker(ids[i::4]) for i in range(4)))
        finally:
            await browser.close()

    # Publish only a complete run. Never reuse rows from an older deployment.
    with output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADERS)
        for site in sorted(ids):
            writer.writerows(results[site])
    print(f"PASS {len(results)} sites | {output}")
