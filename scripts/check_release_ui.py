"""Compare the deployed review desk with the tested build and exercise five cases."""

import argparse
import json
import re
from pathlib import Path

from playwright.sync_api import Browser, expect, sync_playwright

from scripts.check_catalogue import TEAM
from scripts.check_review import check_hosted
from scripts.serve_review import DIST, ROOT


def assets(index: str) -> set[str]:
    paths = set(re.findall(r'(?:src|href)="(/assets/[\w.-]+\.(?:css|js))"', index))
    if not all(any(path.endswith(ext) for path in paths) for ext in (".js", ".css")):
        raise ValueError("Missing production script or stylesheet")
    return paths


def check_outage(browser: Browser) -> None:
    # Isolate this page from the team session. Fail API requests in the browser only.
    with browser.new_context(base_url=TEAM, service_workers="block") as context:
        page = context.new_page()
        page.route("**/*", lambda route: route.continue_()
                   if route.request.url.startswith(TEAM + "/") and route.request.method == "GET"
                   else route.abort())
        page.route("**/api/**", lambda route: route.fulfill(status=503))
        page.goto("/?case=BR051", wait_until="domcontentloaded")
        expect(page.get_by_role("button", name="Retry queues")).to_be_visible()
        expect(page.get_by_role("region", name="Image inspection")).to_be_visible()
        expect(page.locator(".case-row")).to_have_count(0)
        expect(page.locator(".demo-review")).to_have_count(0)
        expect(page.get_by_role("button", name="Save decision")).to_have_count(0)
        expect(page.get_by_role("button", name="Preview report")).to_have_count(0)
        page.get_by_role("combobox", name="Site").select_option("BR021")
        expect(page.get_by_role("heading", name=re.compile("Grove perimeter"))).to_be_visible()
        print("PASS simulated API outage | site navigation available without invented ranks or saves")


def check_deployment(browser: Browser, origin: str, revision: str) -> None:
    with browser.new_context(base_url=origin, service_workers="block") as context:
        page = context.new_page()
        page.route("**/*", lambda route: route.continue_()
                   if route.request.url.startswith(origin + "/") else route.abort())
        page.route("**/api/**", lambda route: route.fulfill(status=503))
        timestamps = set()
        for width, path in [(320, "/"), (390, "/?visits"), (1280, "/")]:
            page.set_viewport_size({"width": width, "height": 720})
            page.goto(path, wait_until="domcontentloaded")
            expect(page.get_by_role("region", name="Site map")).to_be_in_viewport()
            expect(page.get_by_role("heading", name="Review queue")).to_be_in_viewport()
            expect(page.locator(".deployment, .detail, .visit-link, .analytics-toggle")).to_have_count(0)
            page.evaluate("document.fonts.ready")
            assert page.locator(".masthead").evaluate("el => el.scrollWidth <= el.clientWidth")
            stamp = page.locator('meta[name="demeter-deployment"]')
            expect(stamp).to_have_attribute("data-revision", revision)
            expect(stamp).to_have_attribute("data-environment", "Production")
            has_model = (DIST / "evidence/model-results.json").exists()
            expect(stamp).to_have_attribute("data-model", "siamese-v1" if has_model else "none")
            timestamp = stamp.get_attribute("content")
            assert timestamp
            timestamps.add(timestamp)
        assert len(timestamps) == 1
        print(f"PASS deployment {revision} at {timestamps.pop()} | 320, 390 and 1280px")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-key-file", type=Path, required=True)
    parser.add_argument("--revision", help="Verify the deployed metadata against a 12-character Git revision")
    parser.add_argument("--coverage-csv", type=Path, help="Check all RGB-only cases and save a new CSV")
    args = parser.parse_args()
    if args.coverage_csv:
        if args.coverage_csv.exists():
            parser.error("Choose a new CSV path")
        if (DIST / "evidence/model-results.json").exists():
            parser.error("--coverage-csv verifies the RGB-only release")
    if not __debug__:
        parser.error("Enable assertions for the release check")
    expected = assets((DIST / "index.html").read_text(encoding="utf-8"))
    with sync_playwright() as pw:
        # Fixed origin, no redirects and no credentials saved to disk.
        api = pw.request.new_context(base_url=TEAM, timeout=45000)
        try:
            home = api.get("/", max_redirects=0)
            assert home.ok and assets(home.text()) == expected, "Deployed index differs from this build"
            for path in sorted(expected):
                response = api.get(path, max_redirects=0)
                assert response.ok and response.body() == (DIST / path[1:]).read_bytes(), path
                print(f"PASS deployed bytes {path}")
            results = DIST / "evidence/model-results.json"
            if results.exists():
                live = api.get("/evidence/model-results.json", max_redirects=0)
                assert live.ok and live.body() == results.read_bytes(), "Deployed model results differ"
                print("PASS model index matches the verified local run")
            else:
                for path in ("model-results.json", "BR021/model-B.png", "BR021/model-C.png"):
                    response = api.get(f"/evidence/{path}", max_redirects=0)
                    assert response.status == 404, f"Unexpected prediction asset at {path}"
                print("PASS original checkpoint absent, no published prediction assets")
            login = api.post("/api/login", headers={"Origin": TEAM}, max_redirects=0,
                             form={"key": args.team_key_file.read_text(encoding="utf-8").strip()})
            if login.status != 303:
                raise RuntimeError(f"Team sign-in failed ({login.status})")
            listing = api.get("/api/cases", max_redirects=0)
            assert listing.ok, "Unable to fetch authenticated queues"
            queues = listing.json()
            indexed = set()
            for name in ("sites", "additional"):
                indexed.update(json.loads((ROOT / f"frontend/src/{name}.json").read_text(encoding="utf-8")))
            ids = [row["case_id"] for state in ("ranked", "needs_clearer_imagery", "open_review")
                   for row in queues[state] if row["case_id"] in indexed]
            assert len(ids) == len(indexed) and set(ids) == indexed, "Missing or duplicate site"
            print(f"PASS {len(ids)} indexed sites placed exactly once")
            browser = pw.chromium.launch()
            try:
                if args.revision:
                    check_deployment(browser, TEAM, args.revision)
                check_outage(browser)
                session = api.storage_state()
                check_hosted(browser, TEAM, session)
            finally:
                browser.close()
        finally:
            api.dispose()

    if args.coverage_csv:
        import asyncio
        from scripts.check_live_coverage import audit_catalogue

        asyncio.run(audit_catalogue(ids, session, args.revision, args.coverage_csv))


if __name__ == "__main__":
    main()
