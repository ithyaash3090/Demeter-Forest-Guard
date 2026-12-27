"""Run isolated review and export checks across desktop and emulated touch layouts."""

import argparse
import tempfile
from pathlib import Path

from playwright.sync_api import Browser, expect, sync_playwright

from scripts.check_review import check_exports, check_reload, check_sites, get_case, serve

PROFILES = {
    "chromium": (390, 844, True),
    "firefox": (1280, 800, False),
    "webkit": (768, 1024, True),
}


def verify(browser: Browser, name: str) -> None:
    width, height, touch = PROFILES[name]
    with tempfile.TemporaryDirectory() as tmp, serve(Path(tmp)) as url:
        options = dict(base_url=url, viewport={"width": width, "height": height}, has_touch=touch)
        if touch:
            options.update(is_mobile=True, device_scale_factor=2)
        with browser.new_context(**options) as context:
            page = context.new_page()
            page.route("https://**", lambda route: route.abort())
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto("/", wait_until="domcontentloaded")
            check_sites(page, require_images=True)
            if touch:
                row = page.locator(".case-row").filter(has_text="BR012")
                row.tap()
                expect(row).to_have_attribute("aria-pressed", "true")
                inspector = page.get_by_role("region", name="Image inspection")
                followup = inspector.get_by_role("radio").last
                followup.tap()
                expect(followup).to_be_checked()
                page.set_viewport_size({"width": height, "height": width})
                expect(followup).to_be_checked()
                expect(row).to_have_attribute("aria-pressed", "true")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            case = check_reload(page)
            check_exports(page, case, Path(tmp))
            assert not errors, errors

        # A separate browser context must see the same persisted evidence.
        with browser.new_context(base_url=url) as clean:
            page = clean.new_page()
            page.route("https://**", lambda route: route.abort())
            page.goto("/?case=BR021", wait_until="domcontentloaded")
            expect(page.get_by_role("region", name="Case review")).to_be_visible()
            expect(page.get_by_role("region", name="Decision history").get_by_role("listitem")).to_have_count(2)
            assert get_case(page, "BR021") == case
        print(f"PASS {name} {width}x{height} | {'emulated touch' if touch else 'desktop'} | fresh session")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=PROFILES, help="Run only one browser for diagnosis")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to check receipts and layout")
    with sync_playwright() as pw:
        for name in ([args.browser] if args.browser else PROFILES):
            engine = getattr(pw, name)
            browser = engine.launch()
            try:
                print(f"Checking {name} {browser.version}", flush=True)
                verify(browser, name)
            finally:
                browser.close()


if __name__ == "__main__":
    main()
