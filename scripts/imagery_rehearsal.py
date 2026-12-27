"""Read-only date switching, attribution and rendered heatmap checks."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from getpass import getpass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.check_device_layers import SITES, aligned, allowed, origin_of

HOST = "https://demeter-forest-guard.vercel.app"


def difference(before, after):
    """Measure visible change inside the RGB stack, excluding the controls."""
    with Image.open(BytesIO(before)) as base, Image.open(BytesIO(after)) as shown:
        if base.size != shown.size or min(base.size) < 128:
            raise ValueError("Image region is too small or changed size")
        delta = np.abs(np.asarray(base.convert("RGB"), dtype=np.int16)
                       - np.asarray(shown.convert("RGB"), dtype=np.int16)).max(axis=2)
    # A smoke threshold for this walkthrough, not a human perception standard.
    visible = int((delta >= 12).sum())
    if visible < delta.size * 0.001:
        raise ValueError("Heatmap has insufficient visible contrast")
    return dict(pixels=int(delta.size), visible=visible, peak=int(delta.max()))


def inspect(page, site, frames, output):
    from playwright.sync_api import expect

    received = {}
    prefix = f"/evidence/{site}/"
    page.on("response", lambda response: received.update({response.url: response}) if response.ok else None)
    page.goto(f"/?case={site}", wait_until="domcontentloaded")
    panel = page.get_by_role("region", name="Image inspection")
    stack = panel.locator(".preview-stack")
    expect(stack).to_be_visible(timeout=45000)
    rgb = stack.locator("img:not(.preview-overlay)")
    heat = panel.get_by_role("checkbox", name="Heatmap")
    origin = origin_of(page.url.split("?")[0])
    rows = []
    for role, frame in zip("ABCA", [*frames, frames[0]], strict=True):
        if frame["role"] != role:
            raise ValueError("Invalid date order")
        date = frame["acquired"]
        stem = prefix + role + "-" + date
        choice = panel.locator(f'input[type="radio"][value="{role}"]')
        choice.check()
        expect(choice).to_be_checked()
        expect(rgb).to_have_attribute("src", stem + ".png")
        rgb.evaluate("img => img.decode()")
        expect(rgb).to_be_visible()
        expect(stack.locator(".preview-overlay")).to_have_count(0)
        credit = panel.locator("figcaption")
        expect(credit).to_be_visible()
        expect(credit).to_have_text("Contains modified Copernicus Sentinel data · " + date[:4])
        row = dict(role=role, date=date, credit=credit.inner_text(),
                   rgb=hashlib.sha256(received[origin + stem + ".png"].body()).hexdigest())
        if role == 'A':
            expect(heat).to_have_count(0)
        elif site == 'para_hotspot_xingu' and role == 'C':
            expect(heat).to_be_disabled()
        else:
            expect(heat).to_be_enabled()
            expect(heat).not_to_be_checked()

            def snapshot():
                stack.evaluate("el => el.scrollIntoView({block:'center',behavior:'instant'})")
                return stack.screenshot(animations="disabled")

            original = snapshot()
            heat.check()
            expect(panel.get_by_text('Yellow to red', exact=False)).to_be_visible()
            layer = stack.locator(".preview-overlay")
            name = stem + "-heatmap.png"
            expect(layer).to_have_attribute("src", name)
            layer.evaluate("img => img.decode()")
            expect(layer).to_be_visible()
            if not aligned(rgb.bounding_box(), layer.bounding_box()):
                raise ValueError(f"Misaligned heatmap at {site}/{role}")
            rendered = snapshot()
            row["contrast"] = difference(original, rendered)
            row["heatmap"] = hashlib.sha256(received[origin + name].body()).hexdigest()
            for label, data in (("rgb", original), ("heatmap", rendered)):
                (output / f"{site}-{role}-{label}.png").write_bytes(data)
            # Deliberately leave the layer enabled to test reset on date change.
        rows.append(row)
    if rows[0] != rows[-1]:
        raise ValueError(f"Baseline changed on return to {site}")
    return rows


def run(url, output, widths=(390, 1280), login=False):
    origin = origin_of(url)
    if login and origin != HOST:
        raise ValueError("Team sign-in is restricted to the documented host")
    if output.exists() or not widths or len(set(widths)) != len(widths):
        raise ValueError("Use a new output directory and distinct widths")
    sites = json.loads(SITES.read_text(encoding="utf-8"))
    report = dict(origin=origin, captured=datetime.now(timezone.utc).isoformat(), views={})
    from playwright.sync_api import sync_playwright

    with sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            with browser.new_context(base_url=origin, service_workers="block") as context:
                if login:
                    response = context.request.post("/api/login", form={"key": getpass("Team key: ")},
                                                    headers={"Origin": origin}, max_redirects=0)
                    if response.status != 303:
                        raise RuntimeError("Team sign-in failed")
                context.route("**/*", lambda route: route.continue_() if allowed(
                    origin, route.request.method, route.request.url) else route.abort())
                for width in widths:
                    folder = output / str(width)
                    folder.mkdir(parents=True)
                    cases = {}
                    for site, meta in sites.items():
                        page = context.new_page()
                        page.set_viewport_size(dict(width=width, height=900))
                        cases[site] = inspect(page, site, meta["frames"], folder)
                        print(width, site, "A/B/C/A passed", flush=True)
                        page.close()
                    report["views"][str(width)] = cases
        finally:
            browser.close()
    (output / "rehearsal.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--login", action="store_true")
    args = parser.parse_args()
    run(args.url, args.output, login=args.login)
