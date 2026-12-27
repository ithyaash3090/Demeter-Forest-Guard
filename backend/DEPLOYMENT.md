# CPU-Only FastAPI + SQLite Deployment Guide

This service runs the Demeter triage API and persistent SQLite ledger on a CPU-only host without requiring GPU acceleration.

## Runtime Architecture

- **Application entrypoint:** [runtime.py](runtime.py) (`build_deployed_app`, `verify_persistent_storage_across_restarts`, `main`)
- **API definition:** [app.py](app.py) (`create_app`, CORS middleware, structured error handlers)
- **Container image:** [Dockerfile](../Dockerfile)
- **Hosted blueprint:** [render.yaml](../render.yaml)
- **Dependencies:** [requirements.txt](requirements.txt)

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `DEMETER_DB_PATH` | `build/demeter.sqlite3` | Persistent SQLite database path (must remain outside static build directories). |
| `DEMETER_IMAGERY_DIR` | Optional | Directory containing generated preview assets for seeded demo cases. |
| `DEMETER_ALLOWED_ORIGINS` | `*` | Comma-separated CORS origin allowlist for browser clients. |
| `DEMETER_SQLITE_JOURNAL_MODE` | `WAL` | SQLite journal mode applied on boot (`WAL` recommended for concurrent reads/writes). |
| `DEMETER_SQLITE_SYNCHRONOUS` | `NORMAL` | SQLite durability level paired with WAL mode. |
| `DEMETER_MOUNT_FRONTEND` | Auto when `frontend/dist` exists | Serves the static UI alongside the API from `/` when enabled. |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | HTTP bind interface and port for Uvicorn. |

## Persistence & Restart Verification

Run the automated restart-persistence check against a temporary or mounted SQLite volume:

```bash
python -m backend.runtime --verify-persistence --db-path build/verify_restart.sqlite3
```

The verification boots two sequential `FastAPI` instances against the same SQLite database file, records consecutive append-only decisions, runs `PRAGMA integrity_check`, confirms startup seeding never overwrites saved decisions or raw pixel metrics, and checks `/api/cases/{id}/export` decision-history parity.

## Reproducible Five-Case Handover Bundle

Export and cross-verify all five demo cases (`JSON`, `HTML`, and `manifest.json` SHA-256 digests) outside static web builds:

```bash
python -m scripts.export_handover_bundle --output-dir build/handover
```
