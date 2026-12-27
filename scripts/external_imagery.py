"""Verify public release pixels and the deployed credit text from a clean machine."""

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image

from scripts.check_device_layers import SITES, validate_series

HOST = "https://demeter-forest-guard.vercel.app"
EXPECTED = "12f58e3fbe52c3d0618b169199161b81da021e45913f5395f740c6263a762809"
CREDIT = "Contains modified Copernicus Sentinel data"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Unexpected release redirect")


def fetch(path, media):
    request = Request(HOST + path, headers={"Cache-Control": "no-cache"})
    with build_opener(NoRedirect()).open(request, timeout=30) as reply:
        if reply.status != 200 or reply.headers.get_content_type() not in media:
            raise ValueError(f"Unexpected response at {path}")
        data = reply.read(4_194_305)
        if len(data) > 4_194_304:
            raise ValueError(f"Excessive response at {path}")
        return data


def pixels(data, side):
    with Image.open(BytesIO(data)) as img:
        if img.format != "PNG" or img.size != (side, side) or img.n_frames != 1:
            raise ValueError("Wrong release geometry or format")
        return hashlib.sha256(img.convert("RGBA").tobytes()).hexdigest()


def credit_bundle():
    html = fetch("/", {"text/html"}).decode()
    paths = re.findall(r'<script\b[^>]*\bsrc=["\'](/assets/[a-zA-Z0-9_-]+\.js)["\']', html)
    for path in paths:
        script = fetch(path, {"application/javascript", "text/javascript"})
        if CREDIT.encode() in script:
            return hashlib.sha256(script).hexdigest()
    raise ValueError("No published Sentinel attribution found")


def verify():
    sites = json.loads(SITES.read_text(encoding="utf-8"))
    bundle = credit_bundle()
    tasks = {}
    for site, index in sites.items():
        raw = fetch(f"/evidence/{site}/previews.json", {"application/json"})
        manifest = json.loads(raw)
        validate_series(site, index["frames"], manifest, manifest)
        for frame in manifest["frames"]:
            for name in frame["layers"].values():
                tasks[f"{site}/{name}"] = 256 if site.startswith("BR") else 512

    def decode(name):
        return name, pixels(fetch("/evidence/" + name, {"image/png"}), tasks[name])

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(decode, tasks))
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if len(hashes) != 54 or fingerprint != EXPECTED:
        raise ValueError(f"Review changed release pixels or layer inventory ({fingerprint})")
    return dict(origin=HOST, checked=datetime.now(timezone.utc).isoformat(), images=len(hashes),
                sites=len(sites), credit=CREDIT, bundle=bundle, pixels=fingerprint,
                run=os.getenv("GITHUB_RUN_ID"), runner=os.getenv("RUNNER_OS", "local"))


if __name__ == "__main__":
    print("IMAGERY_ACCESS " + json.dumps(verify(), sort_keys=True))
