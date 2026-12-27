"""Check the production review UI locally or inspect a hosted demo without saving decisions."""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from playwright.sync_api import Browser, Locator, Page, Route, expect, sync_playwright

from scripts.serve_review import DIST, ROOT, review_app
from scripts.verify_handover import checked_reference, inspect_file

CASES = {
    "BR051": "ranked",
    "BR012": "ranked",
    "para_hotspot_xingu": "needs_clearer_imagery",
    "BR021": "ranked",
    "tumucumaque_pa": "open_review",
}
QUEUES = {
    "ranked": "Ranked",
    "needs_clearer_imagery": "Needs clearer imagery",
    "open_review": "Open review",
}


@contextmanager
def serve(directory: Path):
    app = review_app(directory / "review.sqlite3", DIST)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Local FastAPI test service did not start")
                time.sleep(0.05)
            yield url
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Local FastAPI test service did not stop")


def get_case(page: Page, case_id: str) -> dict:
    response = page.request.get(f"/api/cases/{case_id}")
    expect(response).to_be_ok()
    record = response.json()
    assert record["case_id"] == case_id
    return record


def check_images(page: Page, case_id: str, frames: list[dict]) -> None:
    panel = page.get_by_role("region", name="Image inspection")
    for index, frame in enumerate(frames):
        choice = panel.get_by_role("radio").nth(index)
        choice.check()
        rgb = panel.locator(".preview-stack img:not(.preview-overlay)")
        expect(rgb).to_be_visible()
        filename = f"{frame['role']}-{frame['acquired']}.png"
        expect(rgb).to_have_attribute("src", f"/evidence/{case_id}/{filename}")
        rgb.evaluate("image => image.decode()")
        panel.locator(".image-tools summary").click()
        layers = ["Cloud mask"]
        if case_id == "para_hotspot_xingu" and frame["role"] == "C":
            expect(panel.get_by_text("No usable pixels", exact=False)).to_be_visible()
            for label in ("Change outline", "Heatmap"):
                expect(panel.get_by_role("checkbox", name=label)).to_be_disabled()
        elif frame["role"] != "A":
            layers.extend(["Change outline", "Heatmap"])
        if frame["role"] == "C":
            panel.locator(".rgb-tools summary").click()
            followup = panel.get_by_role("region", name="Three-date RGB comparison")
            expect(followup).to_be_visible()
            if case_id == "para_hotspot_xingu":
                expect(followup.locator("dd").last).to_have_text("Unavailable")
            for toggle in followup.get_by_role("checkbox").all():
                if toggle.is_enabled():
                    toggle.check()
                    outcome = panel.locator(".preview-overlay").last
                    expect(outcome).to_be_visible()
                    outcome.evaluate("image => image.decode()")
                    assert outcome.bounding_box() == rgb.bounding_box()
                    toggle.uncheck()
        for label in layers:
            panel.get_by_role("checkbox", name=label, exact=True).check()
            overlay = panel.get_by_alt_text(label, exact=True)
            expect(overlay).to_be_visible()
            overlay.evaluate("image => image.decode()")
            assert overlay.bounding_box() == rgb.bounding_box(), (case_id, frame["role"], label)


def check_prediction(page: Page, case_id: str, expected: dict) -> None:
    panel = page.get_by_role("region", name="Model prediction")
    counts = expected["counts"]
    expect(panel).to_contain_text(f"{counts['flagged']:,} of {counts['usable_ab']:,} pixels flagged")
    if "screening" in expected:
        score = expected["screening"]["priority"]
        expect(panel).to_contain_text("Unranked" if score is None else f"{score:.1f} / 100")
        if expected.get("pixel_area_m2") == 100:
            expect(panel).to_contain_text(f"{counts['flagged'] / 100:,.2f} ha")
        expect(page.locator(".date-preview")).to_have_count(3)
        snapshot = None
        for extension in ("json", "html"):
            with page.expect_download() as event:
                panel.locator(f'a[download$=".{extension}"]').click()
            data = event.value.path().read_text(encoding="utf8")
            if extension == "json":
                snapshot = json.loads(data)
                assert snapshot["case_id"] == case_id and snapshot["screening"] == expected["screening"]
                assert snapshot["counts"]["flagged"] == counts["flagged"]
                assert snapshot["confidence_available"] is False
                assert snapshot["persistence"] == (counts["persistent"] / counts["visible"] if counts["visible"] else None)
            else:
                assert snapshot and case_id in data and snapshot["interpretation"] in data
                assert "Cloud cover" in data and len(snapshot["image_quality"]) == 3
    panel.get_by_role("button", name="View predicted change").click()
    mask = page.get_by_alt_text("Predicted change mask")
    expect(mask).to_be_visible(timeout=15000)
    mask.evaluate("img => img.decode()")
    assert mask.bounding_box() == page.locator(".preview-stack img:not(.preview-overlay)").bounding_box()
    panel.get_by_role("checkbox", name="Show predicted change").uncheck()
    page.get_by_role("radio", name=re.compile("Follow-up")).check()
    if counts["usable_ac"]:
        expect(panel).to_contain_text(f"{counts['changed_ac']:,} of {counts['usable_ac']:,} pixels flagged")
        panel.get_by_role("checkbox", name="Show predicted change").check()
        expect(mask).to_be_visible(timeout=15000)
        panel.get_by_role("checkbox", name="Show predicted change").uncheck()
    else:
        expect(panel).to_contain_text("No usable comparison")
        expect(panel.get_by_role("checkbox")).to_have_count(0)
    print(f"PASS {case_id} | model counts and masks")


def check_sites(page: Page, require_images: bool, *, require_empty_history: bool = True) -> None:
    sites = json.loads((ROOT / "frontend/src/sites.json").read_text(encoding="utf-8"))
    expect(page.get_by_role("searchbox", name="Find a case")).to_be_visible()
    run_file = DIST / "evidence/model-results.json"
    run = json.loads(run_file.read_text(encoding="utf8")) if run_file.exists() and require_images else None
    for case_id, state in CASES.items():
        case = get_case(page, case_id)
        assert case["queue_state"] == state, case_id
        if require_empty_history:
            assert not case["decisions"], case_id
        else:
            response = page.request.get(f"/api/cases/{case_id}/export")
            expect(response).to_be_ok()
            assert response.json()["decision_history"] == case["decisions"], case_id
        page.locator(".case-list").get_by_role("button", name=re.compile(rf"^{re.escape(case_id)} ")).click()
        page.locator(".sources summary").click()
        expect(page.get_by_role("region", name="Investigation priority")).to_have_count(0)
        expect(page.get_by_role("button", name="Save decision")).to_have_count(0)
        queue = page.locator(".case-list")
        expect(queue.locator('[aria-pressed="true"]')).to_have_accessible_name(
            re.compile(rf"^{re.escape(case_id)} ")
        )
        source = page.get_by_role("region", name="Source reports")
        expect(source.locator("code")).to_have_text(case["source_id"])
        expect(source.get_by_role("listitem")).to_have_count(len(case["alerts"]))
        for index, report in enumerate(case["alerts"]):
            entry = source.get_by_role("listitem").nth(index)
            expect(entry.locator("strong")).to_have_text(report["source_alert_id"])
            expect(entry.locator("time")).to_have_attribute("datetime", report["alert_date"])
        site = sites[case_id]
        assert case["version"] == site["version"]
        acquisition = page.get_by_role("region", name="Image inspection")
        for index, (frame, expected) in enumerate(zip(case["frames"], site["frames"], strict=True)):
            assert all(frame[k] == expected[k] for k in ("role", "acquired", "stac_id")), case_id
            expect(acquisition.locator("time").nth(index)).to_have_attribute("datetime", frame["acquired"])
        if run:
            check_prediction(page, case_id, run["sites"][case_id])
        if require_images:
            check_images(page, case_id, case["frames"])
        expect(page.get_by_role("region", name="Decision history")).to_be_visible()
        page.get_by_role("button", name="Preview report").click()
        modal = page.get_by_role("dialog", name="Handover report")
        modal.get_by_role("button", name="JSON", exact=True).click()
        report = json.loads(modal.locator("pre").inner_text())
        assert report["case"]["case_id"] == case_id
        assert report["decision_history"] == case["decisions"], case_id
        assert report["case"]["frames"] == case["frames"]
        modal.get_by_role("button", name="Close report").click()
        expect(modal).to_have_count(0)
        print(f"PASS {case_id} | API demo state {QUEUES[state]} | {len(case['alerts'])} source reports")



def check_reload(page: Page) -> dict:
    case_id = "BR021"
    queue_row = page.locator(".case-list").get_by_role("button", name=re.compile("^BR021 "))
    queue_row.click()
    page.locator(".demo-review summary").click()
    before = get_case(page, case_id)
    review = page.get_by_role("region", name="Case review")
    expect(review).to_contain_text(case_id)
    history = review.get_by_role("region", name="Decision history")
    entries = history.get_by_role("listitem")
    receipts = []
    decisions = [
        ("Ana", "monitor", "Compare the grove boundary", "Simulated review · Pará"),
        ("Bo", "request_imagery", "Check <edge> & canopy\nCompare C to B", ""),
    ]
    for reviewer, action, reason, notes in decisions:
        review.get_by_label("Reviewer", exact=True).fill(reviewer)
        review.get_by_role("combobox", name="Action", exact=True).select_option(action)
        review.get_by_label("Reason", exact=True).fill(reason)
        review.get_by_label("Notes (optional)", exact=True).fill(notes)
        with page.expect_response(f"**/api/cases/{case_id}/decision") as saved:
            review.get_by_role("button", name="Save decision").click()
        assert saved.value.status == 201
        row = saved.value.json()
        assert (row["reviewer"], row["action"], row["reason"], row["notes"]) == (reviewer, action, reason, notes)
        assert row["case_id"] == case_id and row["evidence_version"] == before["version"]
        receipts.append(row)
        expect(entries).to_have_count(len(receipts))
        assert get_case(page, case_id)["decisions"] == receipts

    page.reload(wait_until="domcontentloaded")
    page.locator(".demo-review summary").click()
    expect(queue_row).to_have_attribute("aria-pressed", "true")
    expect(entries).to_have_count(2)
    after = get_case(page, case_id)
    assert after["decisions"] == receipts
    assert receipts[0]["decision_id"] < receipts[1]["decision_id"]
    for key in ("source_id", "source", "alert_date", "version", "alerts", "frames", "overlays"):
        assert before[key] == after[key], key
    for i, label in enumerate(("Monitor", "Request clearer imagery")):
        entry = entries.nth(i)
        expect(entry.locator("strong")).to_have_text(f"{label} · {receipts[i]['reviewer']}")
        expect(entry.locator("time")).to_have_attribute("datetime", receipts[i]["created_at"])
        for field in ("reviewer", "reason", "notes"):
            if receipts[i][field]:
                expect(entry).to_contain_text(receipts[i][field])
        expect(entry).to_contain_text(f"Evidence v{receipts[i]['evidence_version']}")
    assert not get_case(page, "BR051")["decisions"]
    print("PASS BR021 | two receipts in save order after reload | original evidence retained")
    return after



def check_history(entries: Locator, rows: list[dict], *, server_html: bool = False) -> None:
    """Check saved values in order, including empty notes, whitespace and HTML-like text."""
    labels = {"dismiss": "Dismiss", "monitor": "Monitor", "request_imagery": "Request clearer imagery"}
    expect(entries).to_have_count(len(rows))
    for index, row in enumerate(rows):
        entry = entries.nth(index)
        expect(entry).to_be_visible()
        expect(entry).to_have_attribute("data-decision-id", str(row["decision_id"]))
        expect(entry).to_have_attribute("data-action", row["action"])
        if not server_html:
            expect(entry).to_have_attribute("data-case-id", row["case_id"])
        heading = f"{labels[row['action']]} · {row['reviewer']}"
        if server_html:
            heading = f"#{row['decision_id']} · {heading}"
        assert entry.locator("strong").first.text_content() == heading, (index, "reviewer or action")
        connector = ": " if server_html else " · "
        fields = [
            f"{row['created_at']} · Evidence v{row['evidence_version']}",
            f"Reason{connector}{row['reason']}",
        ]
        if row["notes"]:
            fields.append(f"Notes{connector}{row['notes']}")
        assert entry.locator("p").all_text_contents() == fields, (index, "decision details")


def download(page: Page, case: dict, fmt: str) -> str:
    with page.expect_download() as event:
        page.get_by_role("button", name=f"Download {fmt.upper()}").click()
    file = event.value
    assert file.suggested_filename == f"Demeter-{case['case_id']}-v{case['version']}.{fmt}"
    return file.path().read_text(encoding="utf-8")


def check_exports(page: Page, case: dict, directory: Path | None) -> None:
    rows = case["decisions"]
    history = page.get_by_role("region", name="Decision history")
    check_history(history.get_by_role("listitem"), rows)
    page.set_viewport_size({"width": 375, "height": 812})
    trigger = page.get_by_role("button", name="Preview report")
    with page.expect_response(f"**/api/cases/{case['case_id']}/export") as response:
        trigger.click()
    assert response.value.status == 200
    modal = page.get_by_role("dialog", name="Handover report")
    preview = modal.frame_locator("iframe")
    check_history(preview.locator("article"), rows)
    html = download(page, case, "html")
    assert html == modal.locator("iframe").get_attribute("srcdoc")
    modal.get_by_role("button", name="JSON", exact=True).click()
    raw = download(page, case, "json")
    assert raw == modal.locator("pre").text_content()
    reference = checked_reference()
    with tempfile.TemporaryDirectory() as temp:
        browser_file = Path(temp) / "browser-handover.json"
        browser_file.write_text(raw, encoding="utf-8")
        database = directory / "review.sqlite3" if directory is not None else None
        verified = inspect_file(browser_file, reference, database)
    assert verified["passed"], verified["errors"]
    payload = json.loads(raw)
    assert payload == response.value.json()
    assert payload["decision_history"] == rows == payload["case"]["decisions"]
    for key in ("case_id", "version", "source_id", "alert_date", "alerts", "frames"):
        assert payload["case"][key] == case[key], key
    assert modal.evaluate("node => node.scrollWidth <= node.clientWidth")
    page.keyboard.press("Escape")
    expect(trigger).to_be_focused()
    # Parse the downloaded document separately, with scripting disabled.
    offline = page.context.browser.new_page(java_script_enabled=False)
    try:
        offline.set_content(html)
        expect(offline.locator("h1")).to_have_text(f"Case {case['case_id']}")
        expect(offline.locator("body")).to_contain_text(payload["exported_at"])
        check_history(offline.locator("article"), rows)
        print("PASS HTML + JSON | both files match their previews and the saved, ordered timeline")
        server = page.request.get(f"/api/cases/{case['case_id']}/export?format=html")
        expect(server).to_be_ok()
        assert "text/html" in server.headers["content-type"]
        offline.set_content(server.text())
        expect(offline.locator("h1")).to_contain_text(case["case_id"])
        check_history(offline.locator("article[data-decision-id]"), rows, server_html=True)
        print("PASS FastAPI HTML | both decisions match the screen")

        if directory is None:
            return  # Hosted checks have no local SQLite file for the CLI.
        subprocess.run(
            [sys.executable, "-m", "backend.exports", case["case_id"],
             "--db", str(directory / "review.sqlite3"), "--out", str(directory)],
            cwd=ROOT, check=True, timeout=60,
        )
        base = directory / f"{case['case_id']}-handover"
        verified = inspect_file(base.with_suffix(".json"), reference, directory / "review.sqlite3")
        assert verified["passed"], verified["errors"]
        print("PASS benchmark, coverage and SQLite snapshot | browser and CLI JSON")
        cli = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        assert cli["decision_history"] == cli["case"]["decisions"] == rows
        assert cli["case"]["case_id"] == case["case_id"]
        offline.set_content(base.with_suffix(".html").read_text(encoding="utf-8"))
        expect(offline.locator("h1")).to_contain_text(case["case_id"])
        check_history(offline.locator("article[data-decision-id]"), rows, server_html=True)
        print("PASS backend.exports CLI | JSON and offline HTML match the screen")
    finally:
        offline.close()
    assert get_case(page, case["case_id"])["decisions"] == rows



def tab_to(page: Page, target: Locator) -> None:
    """Use only sequential keyboard navigation, never focus a control via script."""
    expect(target).to_be_visible()
    for _ in range(24):
        if target.evaluate("element => document.activeElement === element"):
            return
        page.keyboard.press("Tab")
    raise AssertionError(f"Control unreachable via Tab: {target}")


def check_keyboard(page: Page, require_images: bool) -> None:
    page.set_viewport_size({"width": 320, "height": 750})
    page.emulate_media(forced_colors="active", reduced_motion="reduce")
    page.goto("/", wait_until="domcontentloaded")
    expect(page.get_by_role("searchbox", name="Find a case")).to_be_visible()
    key = page.keyboard.press
    key("Tab")
    expect(page.get_by_role("searchbox")).to_be_focused()
    page.keyboard.type("BR012")
    key("Enter")
    review = page.get_by_role("region", name="Case review")
    expect(page.locator(".demo-review summary")).to_be_visible()
    expect(page.locator(".case-list").get_by_role("button", name=re.compile("^BR012 "))).to_contain_text("Selected")
    expect(page.get_by_role("region", name="Case details")).to_be_focused()
    key("Tab")
    expect(page.get_by_role("radio", name=re.compile("Baseline"))).to_be_focused()
    key("ArrowRight")
    expect(page.get_by_role("radio", name=re.compile("Comparison"))).to_be_checked()
    if require_images:
        tab_to(page, page.locator(".image-tools summary"))
        key("Enter")
        cloud = page.get_by_role("checkbox", name="Cloud mask", exact=True)
        expect(cloud).to_be_enabled()
        tab_to(page, cloud)
        key("Space")
        expect(page.get_by_alt_text("Cloud mask", exact=True)).to_be_visible()
    tab_to(page, page.locator(".demo-review summary"))
    key("Enter")
    expect(review).to_contain_text("BR012")
    tab_to(page, review.get_by_label("Reviewer", exact=True))
    page.keyboard.type("Keyboard reviewer")
    key("Tab")
    key("ArrowDown")
    expect(review.get_by_role("combobox", name="Action", exact=True)).to_have_value("escalate")
    key("Tab")
    page.keyboard.type("Check the forest boundary in the field")
    key("Tab")
    page.keyboard.type("Simulated review")
    key("Tab")
    expect(review.get_by_role("button", name="Save decision")).to_be_focused()
    key("Enter")
    expect(review.get_by_role("heading", name="Decision history")).to_be_focused()
    row = review.get_by_role("listitem")
    expect(row).to_contain_text("Escalate · Keyboard reviewer")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "320px overflow"
    key("Tab")
    trigger = review.get_by_role("button", name="Preview report")
    expect(trigger).to_be_focused()
    key("Enter")
    dialog = page.get_by_role("dialog")
    tab_to(page, dialog.get_by_role("button", name="JSON", exact=True))
    key("Space")
    expect(dialog.get_by_role("button", name="JSON", exact=True)).to_have_attribute("aria-pressed", "true")
    tab_to(page, dialog.get_by_role("button", name="Download JSON"))
    with page.expect_download() as event:
        key("Enter")
    payload = json.loads(event.value.path().read_text(encoding="utf-8"))
    assert payload["decision_history"] == get_case(page, "BR012")["decisions"]
    assert dialog.evaluate("node => node.scrollWidth <= node.clientWidth")
    key("Escape")
    expect(trigger).to_be_focused()
    print("PASS keyboard only | site, evidence, save, download and focus restoration at 320px")


def check_hosted(browser: Browser, url: str, storage_state: Path | dict | None) -> None:
    with browser.new_context(
        base_url=url,
        storage_state=storage_state,
        service_workers="block",
        viewport={"width": 390, "height": 844},
    ) as context:
        # The hosted verification only needs same-origin assets and never saves decisions.
        origin = urlsplit(url)[:2]

        def read_only(route: Route) -> None:
            if urlsplit(route.request.url)[:2] == origin and route.request.method in {"GET", "HEAD"}:
                route.continue_()
            else:
                route.abort()

        context.route("**/*", read_only)
        page = context.new_page()
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        response = page.goto("/", wait_until="domcontentloaded")
        assert response and response.ok, "The hosted frontend did not return a successful response"
        expect(page.get_by_role("heading", name="Review queue")).to_be_visible()
        benchmark = page.get_by_role("region", name="Model performance")
        summary = benchmark.locator("summary")
        expect(summary).to_be_visible()
        for value in ("97.23%", "34.58%", "23.97%", "28.31%", "53 test pairs"):
            expect(summary).to_contain_text(value)
        summary.click()
        with page.expect_download() as download:
            benchmark.get_by_role("link", name="Download test results").click()
        saved = json.loads(download.value.path().read_text(encoding="utf8"))
        frozen = json.loads((ROOT / "ml/forest_change_v1.json").read_text(encoding="utf8"))
        model = frozen["models"]["siamese_unet_resnet34"]
        assert saved["checkpoint_sha256"] == model["checkpoint_sha256"]
        assert saved["split_counts"] == frozen["split_counts"]
        assert all(saved["metrics"][k] == v for k, v in model["metrics"].items())
        summary.click()
        print("PASS held-out benchmark and original test results download")
        run_path = DIST / "evidence/model-results.json"
        run = json.loads(run_path.read_text(encoding="utf8")) if run_path.exists() else None
        sites = json.loads((ROOT / "frontend/src/sites.json").read_text(encoding="utf8"))
        for case_id in CASES:
            page.locator(".case-list").get_by_role("button", name=re.compile(rf"^{case_id} ")).click()
            panel = page.get_by_role("region", name="Image inspection")
            expect(panel.locator(".date-preview")).to_have_count(3)
            if run:
                check_prediction(page, case_id, run["sites"][case_id])
            else:
                for ext in ("html", "json"):
                    with page.expect_download() as event:
                        panel.locator(f'a[download$="-imagery.{ext}"]').click()
                    content = event.value.path().read_text(encoding="utf8")
                    if ext == "json":
                        report = json.loads(content)
                        assert report["case_id"] == case_id and report["prediction"] is None
                        assert len(report["frames"]) == 3
                        for actual, expected in zip(report["frames"], sites[case_id]["frames"], strict=True):
                            assert all(actual[k] == v for k, v in expected.items())
                    else:
                        assert case_id in content and "Forest change remains unassessed" in content
            for index, frame in enumerate(sites[case_id]["frames"]):
                panel.get_by_role("radio").nth(index).check()
                rgb = panel.locator(".preview-stack img:not(.preview-overlay)")
                path = f"/evidence/{case_id}/{frame['role']}-{frame['acquired']}.png"
                expect(rgb).to_have_attribute("src", path)
                expect(rgb).to_be_visible()
                rgb.evaluate("image => image.decode()")
                expect(page.locator(".demo-review, .sources")).to_have_count(0)
                if not run:
                    expect(panel.get_by_text("No Siamese U-Net prediction for this site.")).to_be_visible()
                    expect(panel.locator(".change-result, .preview-overlay")).to_have_count(0)
                if case_id == "BR012" and index == 1:
                    panel.locator(".image-tools summary").click()
                    heat = panel.get_by_role("checkbox", name="Heatmap")
                    heat.check()
                    expect(panel.get_by_alt_text("Heatmap", exact=True)).to_be_visible()
                    heat.uncheck()
                    panel.locator(".image-tools summary").click()
            print(f"PASS {case_id} | three dated images and no simulated results")
        assert not errors, errors
        print("PASS hosted UI | five cases with original satellite imagery at phone width")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-images", action="store_true", help="Also verify the staged RGB and mask files")
    parser.add_argument("--url", help="Team demo origin for a read-only check of all five hosted cases")
    parser.add_argument("--storage-state", type=Path, help="Local Playwright session state for the team host")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python assertions. Remove -O or PYTHONOPTIMIZE.")
    if args.storage_state and not args.url:
        parser.error("--storage-state requires --url")
    if args.url:
        parsed = urlsplit(args.url)
        if (parsed.scheme not in {"https", "http"} or not parsed.hostname
                or parsed.username is not None or parsed.path not in {"", "/"}
                or parsed.query or parsed.fragment):
            parser.error("--url must be an HTTP(S) origin without credentials or a path")
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                check_hosted(browser, args.url, args.storage_state)
            finally:
                browser.close()
        return
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            with serve(Path(tmp)) as url:
                page = browser.new_page(base_url=url, viewport={"width": 1440, "height": 950})
                page.set_default_timeout(10000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("https://**", lambda route: route.abort())  # No external map traffic.
                page.goto("/", wait_until="domcontentloaded")
                check_sites(page, args.require_images)
                case = check_reload(page)
                check_exports(page, case, Path(tmp))
                check_keyboard(page, args.require_images)
                assert not errors, errors
                page.close()

            # Reuse the database, without reusing server memory, cookies or local storage.
            with serve(Path(tmp)) as url:
                clean = browser.new_page(base_url=url)
                clean.route("https://**", lambda route: route.abort())
                clean.goto("/?case=BR021", wait_until="domcontentloaded")
                clean.locator(".demo-review summary").click()
                entries = clean.get_by_role("region", name="Decision history").get_by_role("listitem")
                check_history(entries, case["decisions"])
                assert get_case(clean, "BR021") == case
                expect(clean.get_by_role("button", name="Preview report")).to_be_enabled()
                print("PASS restart | fresh browser and new service read both saved decisions")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
