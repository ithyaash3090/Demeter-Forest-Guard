"""Audit five local case bundles through disposable SQLite and FastAPI instances."""

import argparse
import json
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory

import rasterio
from fastapi.testclient import TestClient
from rasterio.warp import transform_bounds

from backend.app import create_app
from backend.db import get_connection, init_db
from backend.models import FrameRecord, OverlaySet
from backend.pipeline import ingest_packaged_imagery_bundle
from .contract import asset_path
from .phase3 import SITES, digest, load


class ManifestParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "pre" and dict(attrs).get("id") == "imagery-manifest":
            self.active = True

    def handle_endtag(self, tag):
        if tag == "pre":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.parts.append(data)


def html_manifest(document):
    parser = ManifestParser()
    parser.feed(document)
    parser.close()
    return json.loads("".join(parser.parts))


def bounds(grid):
    projected = rasterio.transform.array_bounds(
        *reversed(grid["size"]), rasterio.Affine(*grid["transform"]))
    return list(transform_bounds(grid["crs"], "EPSG:4326", *projected))


def spatial_record(case):
    return dict(case_id=case["case_id"], version=case["version"],
                frames=[FrameRecord.model_validate(frame).model_dump(mode="json")
                        for frame in case["frames"]],
                overlays=OverlaySet.model_validate(case["overlays"]).model_dump(mode="json"))


def verify_record(expected, current, extent):
    if spatial_record(current) != expected:
        raise ValueError("Changed acquisition, version, grid or asset path")
    if [f["role"] for f in current["frames"]] != list("ABC"):
        raise ValueError("Expected three ordered acquisitions")
    for frame in current["frames"]:
        actual = bounds(frame["grid"])
        if len(extent) != 4 or not all(abs(a - b) <= 1e-7 for a, b in zip(actual, extent)):
            raise ValueError("Geographic bounds differ from the evidence")


def snapshot(folder, case, report):
    paths = [f[k] for f in case["frames"] for k in ("image", "valid")]
    paths.extend(v for v in case["overlays"].values() if v)
    for role, record in case["layer_index"]["frames"].items():
        paths.extend(record[k] for k in ("outline", "heatmap") if record.get(k))
        paths.extend(report["frames"][role]["assets"].values())
    hashes = {}
    for name in sorted(set(paths)):
        asset_path(name)
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path) != report["sha256"][name]:
            raise ValueError(f"Missing or altered imagery layer {name}")
        hashes[name] = report["sha256"][name]
    return hashes


def checked_save(client, url, request, receipts, expected, extent):
    """Simulate a second reviewer submitting the previous screen after a save."""
    receipt = client.post(url + "/decision", json=request).raise_for_status().json()
    competing = dict(request, reviewer="SIM-STALE", reason="Concurrent review from an older screen")
    rejected = client.post(url + "/decision", json=competing)
    if rejected.status_code != 409:
        raise ValueError(f"Expected stale decision conflict, got {rejected.status_code}")
    current = client.get(url).raise_for_status().json()
    verify_record(expected, current, extent)
    if current["decisions"] != [*receipts, receipt]:
        raise ValueError("Rejected write changed the decision timeline")
    return receipt


def evidence_snapshot(folder):
    case = load(folder / "case.json")
    report = load(folder / "review.json")
    layers = snapshot(folder, case, report)
    metadata = {name: digest(folder / name) for name in ("case.json", "review.json", "payload.json")
                if (folder / name).exists()}
    if metadata["case.json"] != report["sha256"]["case.json"]:
        raise ValueError("Case manifest checksum mismatch")
    return layers, metadata


def audit_case(folder, db):
    case, report = load(folder / "case.json"), load(folder / "review.json")
    expected = spatial_record(case)
    site = expected["case_id"]
    extent = report["bbox_wgs84"]
    if site != folder.name or site != report["case_id"]:
        raise ValueError("Wrong case directory")
    verify_record(expected, case, extent)
    before = evidence_snapshot(folder)
    with get_connection(db) as conn:
        ingest_packaged_imagery_bundle(conn, folder, source_id=f"SIM-QA-{site}",
                                       alert_date="2026-12-20")
    url = f"/api/cases/{site}"
    receipts = []
    for action in ("monitor", "request_imagery", None):
        # A new application and connection exercise reloads without browser caches.
        with TestClient(create_app(db_path=db, seed_on_startup=False)) as client:
            current = client.get(url).raise_for_status().json()
            exported = client.get(url + "/export").raise_for_status().json()
            document = client.get(url + "/export?format=html").raise_for_status().text
            for record in (current, exported["case"], html_manifest(document)):
                verify_record(expected, record, extent)
            if current["decisions"] != receipts or exported["decision_history"] != receipts:
                raise ValueError("Saved decision order or content changed")
            if action:
                request = dict(action=action, reason="Simulated overlay durability check",
                               reviewer="SIM-QA", expected_version=case["version"],
                               expected_last_decision_id=receipts[-1]["decision_id"] if receipts else 0)
                receipts.append(checked_save(client, url, request, receipts, expected, extent))
            if evidence_snapshot(folder) != before:
                raise ValueError("Underlying imagery or provenance changed during review")
    return dict(bounds=extent, layer_count=len(before[0]), decisions_verified=len(receipts),
                stale_writes_rejected=len(receipts), metadata_sha256=before[1],
                evidence_version=case["version"], acquisitions=[f["acquired"] for f in case["frames"]])


def audit(root):
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "simulated.sqlite"
        init_db(db)
        return dict(scope="Simulated report and decisions in a disposable database",
                    cases={site: audit_case(root / site, db) for site in SITES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
