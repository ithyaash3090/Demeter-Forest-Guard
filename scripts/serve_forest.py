"""Loopback-only research review service with immutable evidence and append-only decisions."""

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from backend.models import DecisionCreateRequest, ReviewerFeedbackRequest
from scripts.forest_bundle import crosscheck, digest, gate


class Decision(DecisionCreateRequest):
    evidence: str
    expected_last_decision_id: int


class ForestFeedback(ReviewerFeedbackRequest):
    evidence: str


def verify(bundle, images):
    index = json.loads((bundle / "index.json").read_text())
    src = Path(__file__).resolve().parents[1] / "frontend/src"
    sites = json.loads((src / "sites.json").read_text()) | json.loads(
        (src / "additional.json").read_text()
    )
    if sites.keys() != index["sites"].keys() or len(sites) != 102:
        raise ValueError("Incomplete index")
    reports = {}
    for key, s in sites.items():
        row = index["sites"][key]
        root = bundle / key
        raw = (root / "report.json").read_bytes()
        report = json.loads(raw)
        if (
            sha256(raw).hexdigest() != row["sha256"]
            or report["site"] != key
            or report["frames"] != s["frames"]
            or report["model_sha256"] != index["evaluation"]["model_sha256"]
            or report["confidence_available"] is not False
            or report["threshold"] != index["evaluation"]["threshold"]
        ):
            raise ValueError("Mismatched report " + key)
        n = report["grid"]["size"][0]
        if set(report["rgb"]) != {
            f["role"] + "-" + f["acquired"] + ".png" for f in s["frames"]
        }:
            raise ValueError("Unexpected image names")
        for name, h in report["rgb"].items():
            if digest(images / key / name) != h:
                raise ValueError("Stale image " + key)
        counts = {}
        masks = {}
        for name, h in report["layers"].items():
            f = root / (name + ".png")
            if not name.isalpha() or digest(f) != h:
                raise ValueError("Stale overlay " + key)
            with Image.open(f) as img:
                if img.size != (n, n) or img.mode != "RGBA":
                    raise ValueError("Incorrect overlay geometry")
                alpha = np.asarray(img.getchannel("A")) > 0
                masks[name] = alpha
                counts[name] = int(alpha.sum())
        if "crosscheck" in row:
            feeds = {
                k: masks.get(k, np.zeros((n, n), bool))
                for k in ("alerts", "glad", "radd")
                if k in report["context"]
            }
            for name, mask in feeds.items():
                if int(mask.sum()) != report["context"][name]["pixels"]:
                    raise ValueError("Inconsistent external alert pixels " + key)
            support = masks["forest"] & ~masks["excluded"]
            review = crosscheck(support, masks.get("loss"), feeds)
            total = None if review is None else int(review.sum())
            if (
                total != row["crosscheck"]
                or (total and not np.array_equal(review, masks.get("crosscheck")))
                or (not total and "crosscheck" in masks)
            ):
                raise ValueError("Inconsistent cross-check " + key)
        if (
            row["baseline"] != counts["forest"]
            or row["usable"] != counts["forest"] - counts["excluded"]
            or row["loss"] != counts.get("loss")
            or row["status"] != gate(row["baseline"], row["usable"], row["loss"])
            or row != {**report["metrics"], "sha256": row["sha256"]}
        ):
            raise ValueError("Incorrect measurements " + key)
        reports[key] = report
    return index, reports


def connect(db):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    return conn


def service(bundle, images, dist, db):
    index, reports = verify(bundle, images)
    if any(db.resolve().is_relative_to(p.resolve()) for p in (bundle, dist, images)):
        raise ValueError("Private database required")
    db.parent.mkdir(exist_ok=True, parents=True)
    with closing(connect(db)) as conn, conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS evidence(hash TEXT PRIMARY KEY, site TEXT, report TEXT);
        CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY, hash TEXT NOT NULL, action TEXT,
            reviewer TEXT, reason TEXT, notes TEXT, recorded TEXT);
        CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, hash TEXT NOT NULL, reviewer TEXT NOT NULL,
            classification TEXT NOT NULL, notes TEXT NOT NULL, not_training_label INTEGER NOT NULL DEFAULT 1 CHECK(not_training_label=1),
            recorded TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS freeze_edits BEFORE UPDATE ON decisions BEGIN SELECT RAISE(ABORT,'append only'); END;
        CREATE TRIGGER IF NOT EXISTS freeze_deletes BEFORE DELETE ON decisions BEGIN SELECT RAISE(ABORT,'append only'); END;
        CREATE TRIGGER IF NOT EXISTS freeze_feedback_edits BEFORE UPDATE ON feedback BEGIN SELECT RAISE(ABORT,'append only'); END;
        CREATE TRIGGER IF NOT EXISTS freeze_feedback_deletes BEFORE DELETE ON feedback BEGIN SELECT RAISE(ABORT,'append only'); END;
        """)
        for key, report in reports.items():
            conn.execute(
                "INSERT OR IGNORE INTO evidence VALUES(?,?,?)",
                (index["sites"][key]["sha256"], key, json.dumps(report)),
            )
    app = FastAPI()

    def check(key):
        if key not in reports:
            raise HTTPException(404)
        return index["sites"][key]["sha256"]

    @app.get("/")
    def home():
        return RedirectResponse("/index.html?forest=1")

    @app.get("/forest/index")
    def listing():
        return index

    @app.get("/forest/{key}")
    def detail(key: str):
        h = check(key)
        with closing(connect(db)) as conn:
            rows = conn.execute(
                "SELECT d.* FROM decisions d JOIN evidence e ON d.hash=e.hash WHERE e.site=? ORDER BY d.id",
                (key,),
            )
            feedback_rows = conn.execute(
                "SELECT f.* FROM feedback f JOIN evidence e ON f.hash=e.hash WHERE e.site=? ORDER BY f.id",
                (key,),
            )
            return {
                "evidence": h,
                "report": reports[key],
                "history": [dict(r) for r in rows],
                "feedback": [
                    {**dict(r), "not_training_label": bool(r["not_training_label"])}
                    for r in feedback_rows
                ],
            }

    @app.get("/forest/{key}/evidence/{revision}")
    def previous(key: str, revision: str):
        with closing(connect(db)) as conn:
            row = conn.execute(
                "SELECT report FROM evidence WHERE site=? AND hash=?", (key, revision)
            ).fetchone()
            if not row:
                raise HTTPException(404)
            return json.loads(row["report"])

    @app.post("/forest/{key}/decisions", status_code=201)
    def save(key: str, item: Decision):
        h = check(key)
        with closing(connect(db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute(
                "SELECT COALESCE(MAX(d.id),0) FROM decisions d JOIN evidence e ON d.hash=e.hash WHERE e.site=?",
                (key,),
            ).fetchone()[0]
            if item.evidence != h or item.expected_last_decision_id != last:
                raise HTTPException(409, "Reload evidence and history")
            conn.execute(
                "INSERT INTO decisions(hash,action,reviewer,reason,notes,recorded) VALUES(?,?,?,?,?,?)",
                (
                    h,
                    item.action,
                    item.reviewer,
                    item.reason,
                    item.notes,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return detail(key)

    @app.post("/forest/{key}/feedback", status_code=201)
    def save_feedback(key: str, item: ForestFeedback):
        h = check(key)
        reviewer = item.reviewer.strip()
        if not reviewer:
            raise HTTPException(422, "Reviewer is required")
        with closing(connect(db)) as conn, conn:
            if item.evidence != h:
                raise HTTPException(409, "Reload evidence before recording feedback")
            conn.execute(
                "INSERT INTO feedback(hash,reviewer,classification,notes,not_training_label,recorded) VALUES(?,?,?,?,1,?)",
                (
                    h,
                    reviewer,
                    item.classification,
                    item.notes.strip(),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return detail(key)

    @app.get("/forest/{key}/image/{name}")
    def asset(key: str, name: str):
        check(key)
        report = reports[key]
        if name in report["layers"]:
            file = bundle / key / (name + ".png")
            expected = report["layers"][name]
        elif name in report["rgb"]:
            file = images / key / name
            expected = report["rgb"][name]
        else:
            raise HTTPException(404)
        if digest(file) != expected:
            raise HTTPException(409, "Stale imagery")
        return FileResponse(file, headers={"Cache-Control": "no-store"})

    app.mount("/", StaticFiles(directory=dist))
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path("build/forest-review"))
    p.add_argument("--images", type=Path, default=Path("frontend/public/evidence"))
    p.add_argument("--db", type=Path, default=Path("build/forest-review.sqlite3"))
    p.add_argument("--port", type=int, default=8020)
    args = p.parse_args()
    uvicorn.run(
        service(args.bundle, args.images, Path("frontend/dist"), args.db),
        host="127.0.0.1",
        port=args.port,
    )
