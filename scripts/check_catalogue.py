"""Read-only catalogue verification for the local or hosted review desk."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEAM = "https://demeter-forest-guard-pranav.vercel.app"


def check(client: httpx.Client):
    sites = {}
    for name in ("sites", "additional"):
        sites.update(json.loads((ROOT / f"frontend/src/{name}.json").read_text(encoding="utf-8")))
    listing = client.get("/api/cases").raise_for_status().json()
    queues = {row["case_id"]: name for name in ("ranked", "needs_clearer_imagery", "open_review")
              for row in listing[name] if row["case_id"] in sites}
    assert len(sites) == 102 and sites.keys() == queues.keys()
    print({name: list(queues.values()).count(name) for name in sorted(set(queues.values()))}, flush=True)

    def verify_site(key):
        base = f"/evidence/{key}/"
        manifest = client.get(base + "previews.json").raise_for_status().json()
        assert manifest["case_id"] == key
        report = client.get(f"/api/cases/{key}/export").raise_for_status().json()
        case = report["case"]
        assert case["case_id"] == key and case["queue_state"] == queues[key]
        assert case["decisions"] == report["decision_history"]
        images = 0
        for expected, frame, preview in zip(sites[key]["frames"], case["frames"], manifest["frames"], strict=True):
            for field in ("acquired", "role", "stac_id"):
                assert frame[field] == preview[field] == expected[field], (key, field)
            size = None
            layers = preview["layers"]
            for name in ["image", *(layer for layer in layers if layer != "image")]:
                file = layers[name]
                assert Path(file).name == file and file.endswith(".png")
                with Image.open(BytesIO(client.get(base + file).raise_for_status().content)) as image:
                    image.load()
                    size = size or image.size
                    assert image.size == size, (key, file)
                    images += 1
        if case["source_id"].startswith("SIM-RGB-"):
            raw = manifest["frames"][2]["followup"]
            if raw["flagged"] == 0:
                # The overlay has zero pixels. The API leaves persistence undefined.
                assert raw["persistent"] == 0 and case["metrics"]["persistence"] is None
                raw = {**raw, "persistent": None}
            for field in ("flagged", "visible", "persistent", "state"):
                assert raw[field] == case["metrics"][field], (key, field)
        return images

    with ThreadPoolExecutor(max_workers=5) as pool:
        total = 0
        for index, count in enumerate(pool.map(verify_site, sites), 1):
            total += count
            if index % 10 == 0:
                print(f"Checked {index} sites", flush=True)
    print(f"PASS 102 exports, 306 acquisitions and {total} decoded images including overlays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-key-file", type=Path, help="Sign into the production demo for read-only checks")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    with httpx.Client(base_url=TEAM if args.team_key_file else "http://127.0.0.1:8000",
                      transport=httpx.HTTPTransport(retries=2), timeout=45) as http:
        if args.team_key_file:
            response = http.post("/api/login", headers={"Origin": TEAM},
                                 data={"key": args.team_key_file.read_text().strip()})
            if response.status_code != 303:
                raise RuntimeError("Sign-in failed")
        check(http)
