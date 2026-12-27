"""Verify all imagery and controls. Decision tests run on a disposable database."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from scripts.serve_forest import service


def browser(url):
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        index = page.request.get(url + "/forest/index").json()
        assert len(index["sites"]) == 102
        for width in [1280, 390]:
            page.set_viewport_size({"width": width, "height": 880})
            page.goto(url)
            overlap = sorted(
                (k for k, row in index["sites"].items() if row.get("crosscheck")),
                key=lambda k: (-index["sites"][k]["crosscheck"], k),
            )
            if overlap:
                queue = page.get_by_label("Filter queue")
                queue.select_option("crosscheck")
                expect(page.locator("nav b")).to_have_text(overlap)
                queue.select_option("")
            for num, key in enumerate(index["sites"], 1):
                page.locator("nav b").get_by_text(key, exact=True).click(timeout=4000)
                expect(page.locator("article h1")).to_have_text(key)
                row = index["sites"][key]
                if row.get("crosscheck") and row["loss"] == 0:
                    expect(page.get_by_label("Evidence layer")).to_have_value(
                        "crosscheck"
                    )
                page.locator(".fphoto").evaluate("""async el=>{
                  const art=el.closest('article');
                  async function verify(){
                    await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
                    const images=[...el.querySelectorAll('img')];
                    await Promise.all(images.map(i=>i.decode()));
                    if(!images.length||images.some(i=>i.naturalWidth!==images[0].naturalWidth ||
                         i.naturalHeight!==i.naturalWidth || i.offsetWidth!==images[0].offsetWidth))throw Error('alignment');
                  }
                  for(const btn of art.querySelectorAll('.fdates button')){btn.click();await verify()}
                  const sel=art.querySelector('[aria-label="Evidence layer"]');
                  for(const opt of sel.options){
                    sel.value=opt.value;sel.dispatchEvent(new Event('change',{bubbles:true}));await verify();
                    if(el.querySelectorAll('img').length!==(opt.value?2:1))throw Error('layer');
                  }
                  if(document.documentElement.scrollWidth>innerWidth+2)throw Error('overflow');
                }""")
                if num % 20 == 0:
                    print(width, num, flush=True)
            print("PASS", width, num)
        assert not errors, errors
        b.close()


def audit(bundle, images):
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "review.db"

        def start():
            return TestClient(service(bundle, images, Path("frontend/dist"), db))

        path = "/forest/BR051"
        with start() as client:
            record = client.get(path).json()
            command = {
                "expected_last_decision_id": 0,
                "evidence": record["evidence"],
                "reviewer": "QA",
                "action": "monitor",
                "reason": "Check independent evidence",
            }
            post = path + "/decisions"
            assert (
                client.post(post, json={**command, "evidence": "stale"}).status_code
                == 409
            )
            assert client.post(post, json={**command, "reason": " "}).status_code == 422
            assert client.post(post, json=command).status_code == 201
            assert client.post(post, json=command).status_code == 409
            update = client.post(
                post,
                json={**command, "expected_last_decision_id": 1, "action": "dismiss"},
            )
            assert update.status_code == 201 and len(update.json()["history"]) == 2
            assert client.get(path + "/image/unknown").status_code == 404
        with start() as client:
            assert client.get(path).json() == update.json()
            assert (
                client.get(path + "/evidence/" + record["evidence"]).json()
                == record["report"]
            )
        print("PASS revision, concurrent write rejection, audit and restart")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8020")
    parser.add_argument("--audit", nargs=2, type=Path)
    args = parser.parse_args()
    if args.audit:
        audit(*args.audit)
    else:
        browser(args.url)
