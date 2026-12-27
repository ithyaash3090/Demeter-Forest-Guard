"""Serve the production frontend and review API from one origin."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.app import create_app

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"


def review_app(db_path: Path, dist: Path = DIST) -> FastAPI:
    """Attach only the built frontend, after FastAPI's existing routes."""
    public = dist.resolve()
    database = db_path.resolve()
    if not (public / "index.html").is_file():
        raise RuntimeError("Run npm run build in frontend first")
    if database.is_relative_to(public):
        raise ValueError("Choose a SQLite file outside the published frontend")
    database.parent.mkdir(parents=True, exist_ok=True)
    app = create_app(db_path=database, include_archive=True)
    app.mount("/", StaticFiles(directory=public, html=True), name="frontend")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.getenv("PORT", "8000"))
    parser.add_argument("--db", type=Path, default=os.getenv("DEMETER_DB_PATH", str(ROOT / "build/review-demo.sqlite3")))
    args = parser.parse_args()
    uvicorn.run(review_app(args.db), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
