"""Add the measured Brazil archive to a demo DB without rewriting existing evidence."""

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from .db import SITES_JSON_PATH, upsert_case
from .evidence import evaluate_raw_counts


def add_archive(conn: sqlite3.Connection) -> int:
    sites = json.loads(SITES_JSON_PATH.with_name("additional.json").read_text(encoding="utf-8"))
    counts = json.loads(Path(__file__).with_name("rgb_counts.json").read_text(encoding="utf-8"))
    if sites.keys() != counts.keys() or len(sites) != 97:
        raise ValueError("Incomplete Brazil archive")
    # Serialize the existence check and inserts, including concurrent first requests.
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    existing = dict(conn.execute("SELECT case_id, source_id FROM cases"))
    added = 0
    for key, site in sites.items():
        source_id = f"SIM-RGB-{key}"
        if key in existing:
            if existing[key] != source_id:
                raise ValueError(f"Unrelated case already uses {key}")
            continue
        raw = counts[key]
        values = {name: raw[name] for name in ("flagged", "visible", "persistent")}
        evaluation = evaluate_raw_counts(total_pixels=raw["total"], usable_ab_pixels=raw["usable_ab"], **values)
        if evaluation.imagery_state != raw["state"]:
            raise ValueError(f"Unexpected evidence gate for {key}")
        grid = dict(crs=f"EPSG:{raw['epsg']}", size=[256, 256], pixel_size_m=10,
                    transform=[10, 0, raw["left"], 0, -10, raw["top"]])
        frames = []
        for frame in site["frames"]:
            base = f"/evidence/{key}/{frame['role']}-{frame['acquired']}"
            frames.append(dict(**frame, grid=grid, image=base + ".png", valid=base + "-valid.png"))
        b = frames[1]["image"][:-4]
        # The review scenario starts one day after B. It is not an external alert.
        reported = date.fromisoformat(frames[1]["acquired"]) + timedelta(days=1)
        upsert_case(conn, {
            "case_id": key, "site_id": key, "version": site["version"],
            "title": f"{key} · Sentinel-2 comparison", "source": "Simulated review of measured RGB change",
            "source_id": source_id, "alert_date": reported.isoformat(),
            "latitude": site["latitude"], "longitude": site["longitude"], "frames": frames,
            "metrics": dict(**values, coverage_ab=evaluation.coverage_ab, state=evaluation.imagery_state),
            "overlays": {"outline": b + "-outline.png", "heatmap": b + "-heatmap.png"},
            "missing_inputs": ["fire_context"],
        })
        added += 1
    return added
