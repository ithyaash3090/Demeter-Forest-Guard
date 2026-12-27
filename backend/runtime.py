"""CPU deployment runtime, persistent SQLite configuration, and restart verification."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from .app import create_app
from .db import get_connection, init_db
from .diagnostics import parse_allowed_origins

if TYPE_CHECKING:
    from fastapi import FastAPI

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = REPO_ROOT / "build" / "demeter.sqlite3"
DEFAULT_DIST_DIR = REPO_ROOT / "frontend" / "dist"
ALLOWED_JOURNAL_MODES = frozenset({"WAL", "DELETE", "TRUNCATE", "PERSIST", "MEMORY", "OFF"})
ALLOWED_SYNC_MODES = frozenset({"OFF", "NORMAL", "FULL", "EXTRA"})


@dataclass(frozen=True)
class DeploymentConfig:
    """Resolved CPU-only deployment settings for FastAPI and SQLite."""

    db_path: Path
    imagery_dir: Path | None
    dist_dir: Path
    host: str
    port: int
    allowed_origins: tuple[str, ...]
    mount_frontend: bool
    seed_on_startup: bool
    journal_mode: str = "WAL"
    synchronous_mode: str = "NORMAL"


@dataclass(frozen=True)
class RestartPersistenceReport:
    """Verification report proving SQLite state survives full FastAPI restarts."""

    db_path: str
    journal_mode: str
    synchronous_mode: str
    integrity_check: str
    initial_case_count: int
    restarted_case_count: int
    test_case_id: str
    preserved_decision_count: int
    initial_evidence_version: int
    preserved_audit_events: int
    export_decisions_match: bool
    raw_counts_preserved: bool
    all_passed: bool


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_deployment_config(env: Mapping[str, str] | None = None) -> DeploymentConfig:
    """Load deployment configuration from environment variables with safe defaults."""
    source = os.environ if env is None else env
    db_raw = source.get("DEMETER_DB_PATH", "").strip()
    db_path = Path(db_raw) if db_raw else DEFAULT_DB_PATH

    imagery_raw = source.get("DEMETER_IMAGERY_DIR", "").strip()
    imagery_dir = Path(imagery_raw) if imagery_raw else None

    dist_raw = source.get("DEMETER_FRONTEND_DIST", "").strip()
    dist_dir = Path(dist_raw) if dist_raw else DEFAULT_DIST_DIR

    host = source.get("HOST", "0.0.0.0").strip() or "0.0.0.0"
    port_raw = source.get("PORT", "8000").strip() or "8000"
    port = int(port_raw)
    if port < 1 or port > 65535:
        raise ValueError(f"PORT must be between 1 and 65535, got {port}")

    origins_raw = source.get("DEMETER_ALLOWED_ORIGINS")
    allowed_origins = tuple(parse_allowed_origins(origins_raw))

    mount_default = dist_dir.is_dir()
    mount_frontend = _parse_bool(source.get("DEMETER_MOUNT_FRONTEND"), mount_default)
    seed_on_startup = _parse_bool(source.get("DEMETER_SEED_ON_STARTUP"), True)

    journal_mode = source.get("DEMETER_SQLITE_JOURNAL_MODE", "WAL").strip().upper() or "WAL"
    synchronous_mode = source.get("DEMETER_SQLITE_SYNCHRONOUS", "NORMAL").strip().upper() or "NORMAL"

    return DeploymentConfig(
        db_path=db_path,
        imagery_dir=imagery_dir,
        dist_dir=dist_dir,
        host=host,
        port=port,
        allowed_origins=allowed_origins,
        mount_frontend=mount_frontend,
        seed_on_startup=seed_on_startup,
        journal_mode=journal_mode,
        synchronous_mode=synchronous_mode,
    )


def validate_persistent_db_path(
    db_path: Path | str,
    dist_dir: Path | str | None = None,
) -> Path:
    """Validate SQLite storage path and ensure it is separated from static web builds."""
    resolved_db = Path(db_path).resolve()
    if dist_dir is not None:
        resolved_dist = Path(dist_dir).resolve()
        if resolved_db == resolved_dist or resolved_dist in resolved_db.parents:
            raise ValueError("SQLite database cannot live inside the static build directory")
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    return resolved_db


def configure_sqlite_persistence(
    db_path: Path | str,
    *,
    journal_mode: str = "WAL",
    synchronous: str = "NORMAL",
) -> dict[str, str]:
    """Initialize SQLite schema and apply durable PRAGMA persistence settings."""
    normalized_journal = journal_mode.strip().upper()
    normalized_sync = synchronous.strip().upper()
    if normalized_journal not in ALLOWED_JOURNAL_MODES:
        raise ValueError(f"Unsupported SQLite journal mode: {journal_mode!r}")
    if normalized_sync not in ALLOWED_SYNC_MODES:
        raise ValueError(f"Unsupported SQLite synchronous mode: {synchronous!r}")

    resolved_path = init_db(db_path)
    # SQLite's transaction context does not close the Windows file handle.
    with closing(sqlite3.connect(str(resolved_path))) as conn:
        actual_journal = conn.execute(f"PRAGMA journal_mode = {normalized_journal};").fetchone()[0]
        conn.execute(f"PRAGMA synchronous = {normalized_sync};")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        actual_sync_code = conn.execute("PRAGMA synchronous;").fetchone()[0]
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        conn.commit()

    sync_labels = {0: "OFF", 1: "NORMAL", 2: "FULL", 3: "EXTRA"}
    return {
        "db_path": str(resolved_path),
        "journal_mode": str(actual_journal).upper(),
        "synchronous": sync_labels.get(actual_sync_code, str(actual_sync_code)),
        "integrity_check": str(integrity),
    }


def build_deployed_app(config: DeploymentConfig | None = None) -> FastAPI:
    """Create a production-ready FastAPI application with verified SQLite persistence."""
    cfg = config if config is not None else load_deployment_config()
    safe_db_path = validate_persistent_db_path(cfg.db_path, dist_dir=cfg.dist_dir)
    persistence = configure_sqlite_persistence(
        safe_db_path,
        journal_mode=cfg.journal_mode,
        synchronous=cfg.synchronous_mode,
    )
    app = create_app(
        db_path=safe_db_path,
        include_archive=True,
        imagery_dir=cfg.imagery_dir,
        seed_on_startup=cfg.seed_on_startup,
        allowed_origins=list(cfg.allowed_origins),
    )
    if cfg.mount_frontend:
        if not cfg.dist_dir.is_dir():
            raise FileNotFoundError(
                f"Configured static frontend directory does not exist: {cfg.dist_dir}"
            )
        app.mount("/", StaticFiles(directory=str(cfg.dist_dir), html=True), name="frontend")

    app.state.deployment_config = cfg
    app.state.sqlite_persistence = persistence
    return app


def verify_persistent_storage_across_restarts(
    db_path: Path | str,
    imagery_dir: Path | str | None = None,
    *,
    case_id: str = "BR051",
) -> RestartPersistenceReport:
    """Boot two sequential FastAPI instances on the same SQLite DB and verify persistence."""
    imagery_target = Path(imagery_dir) if imagery_dir is not None else Path(db_path).parent / "imagery"
    cfg = DeploymentConfig(
        db_path=Path(db_path),
        imagery_dir=imagery_target,
        dist_dir=DEFAULT_DIST_DIR,
        host="127.0.0.1",
        port=8000,
        allowed_origins=("*",),
        mount_frontend=False,
        seed_on_startup=True,
        journal_mode="WAL",
        synchronous_mode="NORMAL",
    )

    # Boot 1: initialize schema, seed defaults, and append two audit-preserving decisions
    app_one = build_deployed_app(cfg)
    with TestClient(app_one) as client_one:
        health_one = client_one.get("/health").json()
        if health_one.get("status") != "ok":
            raise RuntimeError(f"Unexpected /health response: {health_one}")
        initial_listing = client_one.get("/api/cases").json()
        initial_detail = client_one.get(f"/api/cases/{case_id}").json()
        initial_version = int(initial_detail["version"])
        initial_metrics = dict(initial_detail["metrics"])

        d1 = client_one.post(
            f"/api/cases/{case_id}/decision",
            json={
                "action": "monitor",
                "reviewer": "DeploymentVerifier-1",
                "reason": "Pre-restart monitoring pass before container recycle",
                "notes": "Persist test round 1",
            },
        )
        d1.raise_for_status()
        d2 = client_one.post(
            f"/api/cases/{case_id}/decision",
            json={
                "action": "escalate",
                "reviewer": "DeploymentVerifier-2",
                "reason": "Confirm append-only decision trail across restart",
                "notes": "Persist test round 2",
            },
        )
        d2.raise_for_status()

    # Boot 2: fresh app instance + startup seed pass must preserve every prior decision & metric
    app_two = build_deployed_app(cfg)
    with TestClient(app_two) as client_two:
        restarted_listing = client_two.get("/api/cases").json()
        restarted_detail = client_two.get(f"/api/cases/{case_id}").json()
        restarted_audit = client_two.get(f"/api/cases/{case_id}/decisions").json()
        exported = json.loads(client_two.get(f"/api/cases/{case_id}/export").text)

    with get_connection(cfg.db_path) as conn:
        integrity = str(conn.execute("PRAGMA integrity_check;").fetchone()[0])

    decisions = restarted_detail["decisions"]
    export_match = (
        exported["decision_history"] == decisions
        and len(decisions) >= 2
        and decisions[-2]["reviewer"] == "DeploymentVerifier-1"
        and decisions[-2]["reason"] == "Pre-restart monitoring pass before container recycle"
        and decisions[-1]["reviewer"] == "DeploymentVerifier-2"
        and decisions[-1]["action"] == "escalate"
    )
    raw_counts_preserved = restarted_detail["metrics"] == initial_metrics
    initial_count = int(initial_listing["total_cases"])
    restarted_count = int(restarted_listing["total_cases"])
    passed = (
        integrity == "ok"
        and initial_count == restarted_count
        and export_match
        and raw_counts_preserved
        and len(restarted_audit["decisions"]) == len(decisions)
    )
    persistence = app_two.state.sqlite_persistence
    return RestartPersistenceReport(
        db_path=persistence["db_path"],
        journal_mode=persistence["journal_mode"],
        synchronous_mode=persistence["synchronous"],
        integrity_check=integrity,
        initial_case_count=initial_count,
        restarted_case_count=restarted_count,
        test_case_id=case_id,
        preserved_decision_count=len(decisions),
        initial_evidence_version=initial_version,
        preserved_audit_events=len(restarted_audit["decisions"]),
        export_decisions_match=export_match,
        raw_counts_preserved=raw_counts_preserved,
        all_passed=passed,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running or verifying the CPU FastAPI + SQLite deployment."""
    parser = argparse.ArgumentParser(description="Demeter CPU FastAPI + SQLite runtime")
    parser.add_argument("--db-path", default=None, help="Override DEMETER_DB_PATH")
    parser.add_argument("--host", default=None, help="Bind host (default from HOST or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from PORT or 8000)")
    parser.add_argument(
        "--no-frontend",
        action="store_true",
        help="Disable static frontend mounting even when frontend/dist exists",
    )
    parser.add_argument(
        "--verify-persistence",
        action="store_true",
        help="Verify persistent SQLite storage across sequential FastAPI restarts and exit",
    )
    args = parser.parse_args(argv)

    cfg = load_deployment_config()
    if args.db_path or args.host or args.port or args.no_frontend:
        cfg = DeploymentConfig(
            db_path=Path(args.db_path) if args.db_path else cfg.db_path,
            imagery_dir=cfg.imagery_dir,
            dist_dir=cfg.dist_dir,
            host=args.host or cfg.host,
            port=args.port or cfg.port,
            allowed_origins=cfg.allowed_origins,
            mount_frontend=False if args.no_frontend else cfg.mount_frontend,
            seed_on_startup=cfg.seed_on_startup,
            journal_mode=cfg.journal_mode,
            synchronous_mode=cfg.synchronous_mode,
        )

    if args.verify_persistence:
        report = verify_persistent_storage_across_restarts(
            db_path=cfg.db_path,
            imagery_dir=cfg.imagery_dir,
        )
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.all_passed else 1

    import uvicorn

    app = build_deployed_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
