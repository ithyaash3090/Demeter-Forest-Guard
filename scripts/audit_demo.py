"""Audit the final local recording and downloads, then check anonymous demo access."""

import argparse
import json
import tempfile
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

from scripts.check_catalogue import TEAM
from scripts.check_review import CASES, check_history
from scripts.check_walkthrough import verify
from scripts.verify_handover import checked_reference, inspect_file


def check_samples(folder: Path) -> None:
    snapshot = folder / "BR021.json"
    result = inspect_file(snapshot, checked_reference())
    assert result["passed"], result["errors"]
    report = json.loads(snapshot.read_text(encoding="utf-8"))
    case = report["case"]
    rows = report["decision_history"]
    assert case["case_id"] == "BR021" and case["decisions"] == rows
    assert [(row["reviewer"], row["action"]) for row in rows] == [
        ("Reviewer A", "monitor"), ("Reviewer B", "dismiss")
    ]
    assert rows[1]["reason"] == "Change outside the grove"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(java_script_enabled=False, offline=True)
            page.set_content((folder / "BR021.html").read_text(encoding="utf-8"))
            expect(page.locator("h1")).to_have_text("Case BR021")
            expect(page.locator("aside")).to_have_text(report["disclaimer"])
            check_history(page.locator("article"), rows)
            for frame in case["frames"]:
                expect(page.get_by_text(
                    f"{frame['role']} · {frame['acquired']} · {frame['stac_id']}", exact=True
                )).to_be_visible()
            expect(page.get_by_text(report["benchmark"]["scope_limitation"], exact=True)).to_be_visible()
        finally:
            browser.close()
    print("PASS BR021 | offline HTML matches both simulated reviews, scenes and benchmark scope")


def check_links(client: httpx.Client) -> None:
    home = client.get("/").raise_for_status()
    assert "Forest Guard" in home.text and 'id="root"' in home.text
    login = client.get("/api/login").raise_for_status()
    assert 'type="password"' in login.text
    for path in ("/api/cases", "/api/cases/BR021/export"):
        assert client.get(path).status_code == 401, f"Unexpected anonymous access response for {path}"
    for site in CASES:
        manifest = client.get(f"/evidence/{site}/previews.json").raise_for_status().json()
        assert manifest["case_id"] == site
        assert [frame["role"] for frame in manifest["frames"]] == ["A", "B", "C"]
    print(f"PASS {TEAM} | app, login and five public manifests available, review data protected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for the submission audit")
    check_samples(args.folder)
    with httpx.Client(base_url=TEAM, timeout=45) as client:
        check_links(client)
    with tempfile.TemporaryDirectory(dir=args.folder) as tmp:
        sheet = Path(tmp) / "chapters.png"
        verify(args.folder / "Demeter.webm", args.ffmpeg, sheet)
        destination = args.folder / "chapters.png"
        sheet.replace(destination)
        print(f"Review all twelve frames in {destination} before signing off.")


if __name__ == "__main__":
    main()

