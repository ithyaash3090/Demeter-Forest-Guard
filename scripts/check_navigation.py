"""Exercise keyboard focus and map resizing against the compiled review UI."""

import tempfile
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

from scripts.check_review import serve


def check_navigation(page: Page) -> None:
    page.goto("/", wait_until="domcontentloaded")
    expect(page.get_by_role("searchbox")).to_be_visible()
    expect(page.get_by_role("region", name="Site map")).to_be_in_viewport()
    expect(page.get_by_role("heading", name="Review queue")).to_be_in_viewport()
    expect(page.locator(".case-row")).to_have_count(102)
    expect(page.locator(".detail, .analytics-toggle, .visit-link, .cluster-guide")).to_have_count(0)
    details = page.get_by_role("region", name="Case details")
    for case_id in ("BR012", "BR021", "BR021"):
        row = page.locator(".case-row").filter(has_text=case_id)
        row.focus()
        page.keyboard.press("Enter")
        expect(details).to_be_focused()
        expect(details).to_be_in_viewport()
        expect(row).to_have_attribute("aria-pressed", "true")
        page.keyboard.press("Tab")
        expect(details.get_by_role("radio").first).to_be_focused()

    # Pan the selected site away from the centre, then cross the layout breakpoint.
    viewport = page.locator(".leaflet-container")
    viewport.scroll_into_view_if_needed()
    viewport.focus()
    page.keyboard.press("ArrowLeft")
    pin = page.locator(".pin.active")
    offset = """node => {
        const box = node.closest('.leaflet-container').getBoundingClientRect();
        const marker = node.getBoundingClientRect();
        return marker.x + marker.width / 2 - box.x - box.width / 2;
    }"""
    expect(page.locator(".leaflet-pan-anim")).to_have_count(0)
    before = pin.evaluate(offset)
    assert abs(before) > 40, before
    page.set_viewport_size({"width": 1080, "height": 820})
    expect(viewport).to_have_css("position", "absolute")
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    after = pin.evaluate(offset)
    assert abs(after - before) < 2, (before, after)
    page.get_by_role("button", name="All sites", exact=True).click()
    expect(details).to_have_count(0)
    expect(page.locator(".pin.active")).to_have_count(0)
    print("PASS queue focus, repeated selection, map pan across resize and overview reset")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so geometry checks are enabled")
    with tempfile.TemporaryDirectory() as tmp, serve(Path(tmp)) as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(base_url=url, viewport={"width": 390, "height": 844})
            page.route("https://**", lambda route: route.abort())
            check_navigation(page)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
