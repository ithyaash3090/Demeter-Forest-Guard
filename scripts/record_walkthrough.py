"""Record a captioned five-minute review of the local production build."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Locator, Page, expect, sync_playwright

from scripts.check_review import check_history, get_case, serve
from scripts.verify_handover import checked_reference, inspect_file
from scripts.serve_review import ROOT

SITES = ("BR051", "BR012", "para_hotspot_xingu", "BR021", "tumucumaque_pa")
CAPTIONS = Path(__file__).with_name("walkthrough.html")


def demonstrate(page: Page, rehearse: bool, samples: Path, database: Path) -> None:
    started = time.monotonic()
    page.goto("/walkthrough", wait_until="domcontentloaded")
    site = page.frame_locator("iframe")
    detail = site.get_by_role("region", name="Case details")
    inspection = detail.get_by_role("region", name="Image inspection")
    review = detail.get_by_role("region", name="Case review")
    history = review.get_by_role("region", name="Decision history")
    evidence = detail.get_by_role("region", name="Model prediction")

    def cue(second: int, chapter: int, title: str, note: str) -> None:
        if not rehearse:
            remaining = started + second - time.monotonic()
            if remaining < -4:
                raise RuntimeError(f"Missed cue at {second}s. Retry after closing other applications.")
            if remaining > 0:
                page.wait_for_timeout(remaining * 1000)
        page.evaluate(
            """([chapter, title, note]) => {
              document.querySelector('#step').textContent = 'CASE 0' + chapter + '  /  05';
              document.querySelector('#title').textContent = title;
              document.querySelector('#note').textContent = note;
              document.querySelectorAll('li').forEach((li, i) => li.classList.toggle('active', i + 1 === chapter));
              const body = document.querySelector('section');
              body.classList.remove('enter');
              void body.offsetWidth;
              body.classList.add('enter');
            }""",
            [chapter, title, note],
        )
        print(f"{second:03}  {title}", flush=True)

    def show(section: Locator) -> None:
        section.evaluate("node => node.scrollIntoView({block: 'start', behavior: 'instant'})")

    def select(index: int) -> None:
        case_id = SITES[index - 1]
        site.locator(".case-list").get_by_role("button", name=re.compile(rf"^{case_id} ")).click()
        expect(review).to_be_visible()
        expect(detail.locator(".detail-heading .status")).to_be_visible()
        show(detail)
        image("A")

    def image(role: str) -> None:
        inspection.locator(f'input[value="{role}"]').check()
        rgb = inspection.locator(".preview-stack img:not(.preview-overlay)")
        expect(rgb).to_be_visible()
        rgb.evaluate("img => img.decode()")
        show(detail)

    def layer(name: str) -> None:
        if name == "Heatmap":
            inspection.get_by_role("button", name="View change heatmap (B)").click()
        else:
            inspection.locator(".layer-options summary").click()
            inspection.get_by_role("checkbox", name=name, exact=True).check()
        expect(inspection.get_by_alt_text(name, exact=True)).to_be_visible()
        show(detail)

    def decision(action: str, reason: str, reviewer: str = "Demo reviewer") -> None:
        if not review.locator(".add-decision[open]").count():
            review.locator(".add-decision summary").click()
        show(review)
        review.get_by_label("Reviewer", exact=True).fill(reviewer)
        review.get_by_role("combobox", name="Action", exact=True).select_option(action)
        review.get_by_label("Reason", exact=True).fill(reason)
        review.get_by_label("Notes (optional)", exact=True).fill("Simulated review for demonstration")

    def save(count: int) -> None:
        review.get_by_role("button", name="Save decision").click()
        expect(history.get_by_role("listitem")).to_have_count(count)
        show(review)

    select(1)
    cue(4, 1, "Start with the field edge", "BR051 starts in July 2023. Use the field shapes and forest boundary as landmarks before comparing dates.")
    page.locator("#cover").evaluate("cover => cover.style.opacity = 0")
    cue(15, 1, "Look for a change", "Switch to July 2024. A vegetation drop could reflect crops or grass. The reviewer needs more context.")
    image("B")
    cue(27, 1, "Check persistence", "Use July 2025 to ask whether the same patch still differs from the baseline. Check the outline against the RGB image.")
    image("C")
    layer("Change outline")
    cue(38, 1, "Check the detector", "Flags indicate image change. Crops and seasonal differences can also trigger the model.")
    show(evidence if evidence.is_visible() else inspection)
    cue(50, 2, "Follow the boundary", "BR012 has a separate alert date and three image dates. Start with the July 2023 forest edge.")
    select(2)
    cue(63, 2, "Compare the edge", "Look at July 2024. Compare the same features on both sides of the boundary before adding a layer.")
    image("B")
    cue(74, 2, "Turn on the heatmap", "Yellow and red show the magnitude of an RGB difference from the baseline on usable pixels. This is a visual cue only.")
    layer("Heatmap")
    cue(88, 2, "Check the third date", "Switch to July 2025. Compare the outline to the visible boundary before deciding what needs field verification.")
    image("C")
    layer("Change outline")
    cue(102, 2, "Document the concern", "The reviewer selects Escalate and records a specific reason. Only external evidence can support a legal conclusion.")
    decision("escalate", "Field verification needed along the forest boundary.")
    cue(116, 2, "Save the decision", "The timeline keeps the reviewer, reason, notes, timestamp and evidence version together for the next person.")
    save(1)
    cue(130, 3, "A different queue", "Xingu needs clearer imagery. Check the September comparison before looking at the December follow-up.")
    select(3)
    image("B")
    cue(142, 3, "Clouds obscure the view", "The December 2026 image has no usable pixels for this comparison. The heatmap and outline are unavailable.")
    image("C")
    expect(inspection.get_by_text("No usable pixels on this date.", exact=True)).to_be_visible()
    cue(155, 3, "Inspect the cloud mask", "White marks clouds and cirrus. Missing visibility cannot establish that an alert is resolved.")
    layer("Cloud mask")
    cue(168, 3, "Leave the case unranked", "The follow-up fails the 70% visibility gate. Persistence is unavailable. A clearer observation is needed.")
    show(evidence if evidence.is_visible() else inspection)
    cue(185, 4, "Two reports, one case", "BR021, also called FG-02, links two simulated alerts approximately 240 metres and six days apart. Both identifiers remain visible.")
    select(4)
    detail.locator(".sources summary").click()
    reports = detail.get_by_role("region", name="Source reports")
    expect(reports.get_by_role("listitem")).to_have_count(2)
    show(reports)
    cue(197, 4, "Inspect the grove", "Compare the changed field strips with the central grove. The outline is an aid to inspection. Confirm the boundary independently.")
    image("B")
    layer("Change outline")
    cue(204, 4, "Check the follow-up", "Use the final observation to check the position of the grove against the field boundaries.")
    image("C")
    cue(209, 4, "Start a review", "The first reviewer flags the boundary for comparison. Saving a review creates a new entry in the case history.")
    decision("monitor", "Compare the edge of the grove with the follow-up.", "Reviewer A")
    save(1)
    cue(218, 4, "Record a second view", "In this simulated outcome, the change lies outside the grove. The second reviewer records why they dismissed the alert.")
    decision("dismiss", "Change outside the grove", "Reviewer B")
    save(2)
    cue(230, 4, "Hand over both decisions", "Open the saved report and download JSON. Check that both reviewers and the reasons remain in order.")
    review.get_by_role("button", name="Preview report").click()
    dialog = site.get_by_role("dialog")
    dialog.get_by_role("button", name="JSON", exact=True).click()
    with page.expect_download() as event:
        dialog.get_by_role("button", name="Download JSON").click()
    snapshot = samples / "BR021.json"
    event.value.save_as(snapshot)
    verified = inspect_file(snapshot, checked_reference(), database)
    assert verified["passed"], verified["errors"]
    payload = json.loads(snapshot.read_text(encoding="utf-8"))
    rows = get_case(page, "BR021")["decisions"]
    assert payload["decision_history"] == rows and len(rows) == 2
    dialog.locator("pre").evaluate("""node => {
        const offset = node.textContent.indexOf('"decision_history"');
        const range = document.createRange();
        range.setStart(node.firstChild, offset);
        range.collapse(true);
        node.scrollTop += range.getBoundingClientRect().top - node.getBoundingClientRect().top - 20;
    }""")
    cue(238, 4, "Check the offline copy", "The HTML file carries both decisions, with their timestamps and evidence versions.")
    dialog.get_by_role("button", name="HTML", exact=True).click()
    html = dialog.frame_locator("iframe")
    check_history(html.locator("article"), rows)
    show(html.locator("article").first)
    with page.expect_download() as event:
        dialog.get_by_role("button", name="Download HTML").click()
    offline = samples / "BR021.html"
    event.value.save_as(offline)
    assert offline.read_text(encoding="utf-8") == dialog.locator("iframe").get_attribute("srcdoc")
    cue(245, 5, "Keep the time limit clear", "The local Hansen Global Forest Change loss-year tile records no loss here through 2024. This historical reference ends before these images.")
    dialog.get_by_role("button", name="Close report").click()
    select(5)
    cue(260, 5, "Inspect October 2026", "Compare the October observation with the August 2025 baseline. Historical coverage cannot establish the current condition of the site.")
    image("B")
    cue(273, 5, "Keep the case open", "Check the follow-up directly. Even a small mask can miss changes. The reviewer can ask for more evidence.")
    image("C")
    benchmark = payload["benchmark"]
    iou = {m["model_name"]: m["iou"] for m in benchmark["models"]}
    cue(285, 5, "What the benchmark measures",
        f"On {benchmark['split_counts']['test']} held-out Forest-Change pairs, pixel IoU was "
        f"{iou['rgb_diff_baseline']:.3f} for RGB and {iou['siamese_unet_resnet34']:.3f} for Siamese U-Net. "
        "These results cannot establish accuracy in Brazil.")
    expect(review).to_be_visible()
    review.get_by_role("button", name="Preview report").click()
    heading = html.get_by_role("heading", name="Forest-Change benchmark")
    expect(heading).to_be_visible()
    show(heading)
    if not rehearse:
        page.wait_for_timeout(max(0, (started + 300 - time.monotonic()) * 1000))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearse", action="store_true", help="Check the steps without recording or waiting")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Rehearsal requires Python assertions")
    with tempfile.TemporaryDirectory() as tmp, serve(Path(tmp)) as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
        size = {"width": 1600, "height": 900}
        options = {} if args.rehearse else {"record_video_dir": tmp, "record_video_size": size}
        context = browser.new_context(base_url=url, viewport=size, **options)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("https://**", lambda route: route.abort())
        page.route("**/walkthrough", lambda route: route.fulfill(path=CAPTIONS, content_type="text/html; charset=utf-8"))
        try:
            samples = Path(tmp) / "samples"
            samples.mkdir()
            demonstrate(page, args.rehearse, samples, Path(tmp) / "review.sqlite3")
            assert not errors, errors
        finally:
            context.close()
        if not args.rehearse:
            destination = ROOT / "build" / time.strftime("walkthrough-%Y%m%d-%H%M%S")
            destination.mkdir(parents=True)
            page.video.save_as(destination / "Demeter.webm")
            for sample in samples.iterdir():
                (destination / sample.name).write_bytes(sample.read_bytes())
            print(f"Recording and simulated exports saved to {destination}")
        browser.close()


if __name__ == "__main__":
    main()
