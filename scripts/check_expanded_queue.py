"""Build a separate 300-row queue and test it without changing the site index."""

import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Route, expect, sync_playwright

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def check(browser: Browser, dist: Path, width: int, height: int) -> None:
    def assets(route: Route) -> None:
        path = urlsplit(route.request.url)
        file = (dist / (path.path.lstrip("/") or "index.html")).resolve()
        if path.netloc == "fixture.invalid" and file.is_relative_to(dist) and file.is_file():
            route.fulfill(path=file)
        else:
            route.abort()

    page = browser.new_page(viewport={"width": width, "height": height})
    page.route("**/*", assets)
    page.goto("https://fixture.invalid/")
    rows = page.locator(".case-row")
    expect(rows).to_have_count(300)
    page.evaluate("document.fonts.ready")
    results = page.locator(".queue-results")
    assert results.evaluate("el => el.scrollHeight > el.clientHeight")
    rows.last.scroll_into_view_if_needed()
    expect(rows.last).to_be_in_viewport()
    assert results.evaluate("el => el.scrollTop > 0 && el.scrollWidth <= el.clientWidth")
    rows.last.focus()
    page.keyboard.press("Enter")
    expect(rows.last).to_have_attribute("aria-pressed", "true")
    search = page.get_by_role("searchbox")
    search.fill("  SECTOR 98 ")
    expect(rows).to_have_count(3)
    expect(page.get_by_role("status")).to_contain_text("Selection outside results")
    page.get_by_role("combobox", name="Queue", exact=True).select_option("ranked")
    expect(rows).to_have_count(1)
    expect(rows).to_have_accessible_name(re.compile("^SIM-ranked-98 "))
    search.fill("SIM-open_review-100")
    expect(page.get_by_text("No matching cases", exact=False)).to_be_visible()
    page.get_by_role("button", name="Clear filters").click()
    expect(search).to_be_focused()
    expect(rows).to_have_count(300)
    expect(rows.last).to_have_attribute("aria-pressed", "true")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.close()
    print(f"PASS {width}x{height} | 300 rows, scrolling, identity, selection and combined filters")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O to check overflow")
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        subprocess.run([
            "node", "node_modules/vite/bin/vite.js", "build", "qa",
            "--config", "vite.config.ts", "--outDir", tmp,
        ], cwd=FRONTEND, check=True)
        browser = pw.chromium.launch()
        try:
            for size in [(320, 640), (768, 1024), (1024, 680), (1440, 900)]:
                check(browser, Path(tmp).resolve(), *size)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
