"""Capture a read-only, per-layer browser audit for the five priority sites."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from PIL import Image

from scripts.stage_frontend_previews import SITES

LABELS = {
    "image": "Original imagery", "cloud": "Cloud mask", "outline": "Change outline",
    "heatmap": "Heatmap", "fire": "Fire detections", "persistent": "Still above threshold",
    "below": "Now below threshold", "obscured": "Unusable at C",
}


def origin_of(url):
    parts = urlsplit(url)
    if (not parts.hostname or parts.username is not None or parts.path not in ("", "/")
            or parts.query or parts.fragment or parts.scheme not in ("http", "https")):
        raise ValueError("Provide a bare origin without credentials or query parameters")
    if parts.scheme == "http" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Use HTTPS for a hosted review")
    return f"{parts.scheme}://{parts.netloc}"


def allowed(origin, method, url):
    return method in ("GET", "HEAD") and urlsplit(url)[:2] == urlsplit(origin)[:2]


def validate_series(site, index, manifest, reference):
    if manifest["case_id"] != site or reference["case_id"] != site:
        raise ValueError(f"{site} case mismatch")
    for role, frame, actual, staged in zip("ABC", index, manifest["frames"], reference["frames"], strict=True):
        if frame["role"] != role or any(actual[k] != frame[k] or staged[k] != frame[k]
                                      for k in ("role", "acquired", "stac_id")):
            raise ValueError(f"{site}/{role} scene mismatch")
        layers = actual["layers"]
        if layers != staged["layers"] or not {"image", "cloud"} <= layers.keys():
            raise ValueError(f"{site}/{role} layer inventory mismatch")
        expected_change = role != "A" and not (site == "para_hotspot_xingu" and role == "C")
        if any((key in layers) != expected_change for key in ("outline", "heatmap")):
            raise ValueError(f"{site}/{role} unexpected change layer availability")
        for key in ("usable_fraction", "cloud_fraction", "threshold", "followup", "fire_count"):
            if actual.get(key) != staged.get(key):
                raise ValueError(f"{site}/{role} changed {key}")
        for kind, name in layers.items():
            suffix = "" if kind == "image" else "-" + kind
            if kind not in LABELS or name != f"{role}-{frame['acquired']}{suffix}.png":
                raise ValueError(f"{site}/{role} unexpected layer path")


def aligned(rgb, overlay):
    if not rgb or not overlay or min(rgb["width"], rgb["height"]) <= 0:
        return False
    return all(abs(rgb[k] - overlay[k]) <= 0.25 for k in ("x", "y", "width", "height"))


def compare_png(data, reference, record=False):
    """Distinguish alternate lossless encodings from changed imagery."""
    with Image.open(BytesIO(data)) as actual:
        if actual.format != "PNG" or actual.size not in ((256, 256), (512, 512)) or actual.n_frames != 1:
            raise ValueError(f"Invalid PNG layout in {reference.name}")
        pixels = actual.convert("RGBA").tobytes()
        identical = False
        if reference.is_file():
            with Image.open(reference) as original:
                if actual.size != original.size:
                    raise ValueError(f"Changed dimensions in {reference.name}")
                identical = pixels == original.convert("RGBA").tobytes()
        if not identical and not record:
            raise ValueError(f"Changed pixels in {reference.name}")
        digest = hashlib.sha256(data).hexdigest()
        return dict(sha256=digest, size=list(actual.size), identical_pixels=identical,
                    identical_bytes=reference.is_file() and digest == hashlib.sha256(reference.read_bytes()).hexdigest())


def public_assets(url, source, destination, record=False):
    """Verify the public static release separately from authenticated UI checks."""
    import httpx

    origin = origin_of(url)
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a fresh destination outside the staged imagery")
    sites = json.loads(SITES.read_text(encoding="utf-8"))
    report = dict(origin=origin, scope="Public PNGs only. No authenticated UI or device sign-off.",
                  captured=datetime.now(timezone.utc).isoformat(), cases={}, differences={})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, httpx.Client(
            base_url=origin, follow_redirects=False, timeout=20, headers={"Cache-Control": "no-cache"}) as client:
        stage = Path(tmp) / "evidence"
        for site, index in sites.items():
            folder = stage / site
            folder.mkdir(parents=True)
            prefix = f"/evidence/{site}/"
            response = client.get(prefix + "previews.json").raise_for_status()
            manifest = response.json()
            reference = json.loads((source / site / "previews.json").read_text(encoding="utf-8"))
            validate_series(site, index["frames"], manifest, manifest if record else reference)
            changes = []
            for live, local in zip(manifest["frames"], reference["frames"], strict=True):
                for key in ("role", "stac_id", "acquired", "usable_fraction", "cloud_fraction", "threshold"):
                    if live.get(key) != local.get(key):
                        raise ValueError(f"{site} incompatible {key}")
                if live.get("followup") != local.get("followup"):
                    changes.append(dict(hosted=live.get("followup"), local=local.get("followup")))
                if live["layers"] != local["layers"]:
                    changes.append(dict(hosted=live["layers"], local=local["layers"]))
            (folder / "previews.json").write_bytes(response.content)

            def fetch(name):
                reply = client.get(prefix + name).raise_for_status()
                if reply.headers.get("content-type", "").split(";")[0] != "image/png":
                    raise ValueError(f"Expected PNG for {site}/{name}")
                evidence = compare_png(reply.content, source / site / name, record)
                (folder / name).write_bytes(reply.content)
                return name, evidence

            names = [name for frame in manifest["frames"] for name in frame["layers"].values()]
            with ThreadPoolExecutor(max_workers=4) as pool:
                report["cases"][site] = dict(pool.map(fetch, names))
            changes.extend(name for name, item in report["cases"][site].items() if not item["identical_pixels"])
            if changes:
                report["differences"][site] = changes
        (stage / "public.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(destination)
    return sum(map(len, report["cases"].values()))


def capture(page, origin, site, index, source, output):
    from playwright.sync_api import expect

    responses = {}

    def record(response):
        if response.url.startswith(f"{origin}/evidence/{site}/") and response.ok:
            responses[urlsplit(response.url).path] = response

    page.on("response", record)
    page.set_default_timeout(45000)
    expect.set_options(timeout=30000)
    result = page.goto(f"/?case={site}", wait_until="domcontentloaded")
    if not result or not result.ok or urlsplit(page.url).path != "/":
        raise RuntimeError(f"{site} review unavailable, check deployment or sign-in")
    panel = page.get_by_role("region", name="Image inspection")
    stack = panel.locator(".preview-stack")
    expect(stack).to_be_visible(timeout=45000)
    prefix = f"/evidence/{site}/"
    manifest = responses[prefix + "previews.json"].json()
    reference = json.loads((source / "previews.json").read_text(encoding="utf-8"))
    validate_series(site, index, manifest, reference)
    output.mkdir()
    rows = []
    for number, frame in enumerate(manifest["frames"]):
        panel.get_by_role("radio").nth(number).check()
        expect(panel.locator("time").nth(number)).to_have_attribute("datetime", frame["acquired"])
        rgb = stack.locator("img:not(.preview-overlay)")
        expect(rgb).to_have_attribute("src", prefix + frame["layers"]["image"])
        rgb.evaluate("node => node.decode()")
        expect(rgb).to_be_visible()
        panel.locator(".layer-options summary").click()
        if frame["role"] == "C":
            panel.locator(".rgb-followup summary").click()
        for kind, filename in frame["layers"].items():
            if kind == "fire":
                continue  # Outside the Sentinel-2 review.
            layer = rgb
            if kind != "image":
                if kind == "heatmap":
                    panel.get_by_role("button", name=f"View change heatmap ({frame['role']})").click()
                else:
                    toggle = panel.get_by_role("checkbox", name=re.compile("^" + LABELS[kind]))
                    toggle.check()
                layer = stack.locator(".preview-overlay")
                expect(layer).to_have_count(1)
            expect(layer).to_have_attribute("src", prefix + filename)
            layer.evaluate("node => node.decode()")
            expect(layer).to_be_visible()
            # Use the same viewport position for each toggle, including controls
            # that scroll the image to the edge of a narrow screen.
            stack.evaluate("node => node.scrollIntoView({block:'center', behavior:'instant'})")
            box = layer.bounding_box()
            if not aligned(rgb.bounding_box(), box):
                raise ValueError(f"{site}/{filename} shifted in the browser")
            box["scroll"] = page.evaluate("window.scrollY")
            data = responses[prefix + filename].body()
            fingerprint = hashlib.sha256(data).hexdigest()
            if fingerprint != hashlib.sha256((source / filename).read_bytes()).hexdigest():
                raise ValueError(f"{site}/{filename} differs from staged release")
            shot = stack.screenshot(path=output / filename, animations="disabled", scale="css")
            rows.append(dict(role=frame["role"], date=frame["acquired"], layer=kind,
                             file=filename, sha256=fingerprint, box=box,
                             render_sha256=hashlib.sha256(shot).hexdigest()))
            if kind != "image":
                if kind == "heatmap":
                    panel.get_by_role("button", name=f"Hide change heatmap ({frame['role']})").click()
                else:
                    toggle.uncheck()
                expect(stack.locator(".preview-overlay")).to_have_count(0)
    return rows


def run(url, source, destination, width, state=None, engine="chromium"):
    from playwright.sync_api import sync_playwright

    origin = origin_of(url)
    if not 320 <= width <= 2048:
        raise ValueError("Use a viewport width from 320 to 2048 CSS pixels")
    if state and (urlsplit(origin).scheme != "https" or not state.is_file()):
        raise ValueError("Supply an existing authenticated state file only for HTTPS")
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a fresh output directory outside the evidence")
    sites = json.loads(SITES.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    audit = dict(schema=1, origin=origin, browser=engine, width=width,
                 captured=datetime.now(timezone.utc).isoformat(),
                 device="Browser viewport only. Physical device identity requires separate evidence.",
                 cases={})
    with TemporaryDirectory(dir=destination.parent) as tmp, sync_playwright() as pw:
        stage = Path(tmp) / "capture"
        stage.mkdir()
        browser = getattr(pw, engine).launch()
        try:
            audit["version"] = browser.version
            with browser.new_context(base_url=origin, storage_state=state, service_workers="block",
                                     viewport={"width": width, "height": 844}, has_touch=width < 600) as context:
                def guard(route):
                    request = route.request
                    if allowed(origin, request.method, request.url):
                        route.continue_()
                    else:
                        route.abort()

                context.route("**/*", guard)
                for site, index in sites.items():
                    page = context.new_page()
                    audit["cases"][site] = capture(page, origin, site, index["frames"],
                                                   source / site, stage / site)
                    page.close()
        finally:
            browser.close()
        (stage / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(destination)
    return sum(map(len, audit["cases"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("frontend/public/evidence"))
    parser.add_argument("--storage-state", type=Path)
    parser.add_argument("--public-only", action="store_true", help="Compare public assets without credentials")
    parser.add_argument("--record-release", action="store_true",
                        help="Collect divergent public previews for investigation, never as release approval")
    parser.add_argument("--width", type=int, default=390)
    parser.add_argument("--browser", choices=("chromium", "webkit", "firefox"), default="chromium")
    args = parser.parse_args()
    if args.public_only:
        if args.storage_state:
            parser.error("Public checks do not use session data")
        print("Collected public layers", public_assets(args.url, args.reference, args.output, args.record_release))
        if args.record_release:
            print("Diagnostic capture only. Review differences in public.json before sign-off.")
    else:
        if args.record_release:
            parser.error("--record-release requires --public-only")
        print("Verified browser layers", run(args.url, args.reference, args.output, args.width,
                                             args.storage_state, args.browser))
