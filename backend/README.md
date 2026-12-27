# Demeter Backend Setup & Operations Guide

The FastAPI + SQLite triage backend runs completely on CPU and powers queue gating, spatial-temporal alert clustering, normalized priority scoring, append-only decision persistence, and reproducible JSON/HTML exports.

## 1. Local Setup

Run from the repository root (`Demeter-Forest-Guard/`):

```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI UI is served at `/docs` and `/redoc`, and the liveness check at `/health`.

## 2. Core Verification & QA Commands

```bash
# Run full Python unit test suite (including backend API, ledger, QA, and imagery tests)
python -m unittest discover -s tests -v

# Execute independent clean-DB multi-route QA regression checks (empty + seeded)
python -m scripts.run_independent_qa --include-seeded --markdown

# Verify SQLite persistence and append-only audit survival across FastAPI restarts
python -m backend.runtime --verify-persistence --db-path build/verify_restart.sqlite3

# Verify priority normalization, snapshot completeness, and export byte parity
python -m backend.reconcile

# Export and offline-verify the five-case handover bundle
python -m scripts.export_handover_bundle --output-dir build/handover

# Verify OpenAPI metadata completeness and regenerate/check OPENAPI_REFERENCE.md
python -m backend.docs_exporter --verify
```

## 3. Related Documents

- [Backend Architecture Overview](ARCHITECTURE.md)
- [OpenAPI Endpoint Reference](OPENAPI_REFERENCE.md)
- [CPU Deployment Guide](DEPLOYMENT.md)
- [Repository Root README](../README.md)
