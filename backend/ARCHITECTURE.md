# Demeter Backend Architecture Overview

This document describes the modular backend architecture implemented in `backend/` for Team Texperts (`HLT-EI-13`).

## System Dataflow

```mermaid
flowchart LR
    Alerts["Alert Sources (GFW / PRODES / DETER)"] --> Cluster["clustering.py (DBSCAN 500m, 14d)"]
    Imagery["Three-Date Imagery (A < B < C)"] --> Validation["validation.py (Chronology & Grid Checks)"]
    Imagery --> Evidence["evidence.py (A∩B, A∩C <70% Gate)"]
    Cluster --> Triage["triage.py & scoring.py (Queue & 100-pt Normalized Score)"]
    Evidence --> Triage
    Validation --> Triage
    Triage --> DB["db.py + schema.sql (SQLite Append-Only Store)"]
    DB --> Ledger["ledger.py (SHA-256 Chain & Triggers)"]
    DB --> Exports["exports.py (JSON & CSP HTML Handovers)"]
    DB --> API["app.py (FastAPI Endpoints + CORS + Error Envelopes)"]
```

## Module Ownership & Responsibilities

| Module | Responsibility | Link |
| --- | --- | --- |
| API Entrypoint | FastAPI routes, lifespan initialization, OpenAPI metadata & error handlers | [app.py](app.py) |
| Schemas & Contracts | Strict Pydantic models, finite checks, and safe `case_id` validation | [models.py](models.py) |
| Schema & Triggers | SQLite tables plus 6 append-only mutation/delete ABORT triggers | [schema.sql](schema.sql) |
| Storage & Audit Trail | Connection management, case ingestion, optimistic locks, and seeding | [db.py](db.py) |
| DBSCAN Clustering | Great-circle clustering (`500 m`, `14 days`) retaining singletons & unique dates | [clustering.py](clustering.py) |
| Evidence Gate | `A∩B` tile usability, `A∩C` persistence, and `<70%` / empty-mask rules | [evidence.py](evidence.py) |
| Queue Triage | Separation of `ranked`, `needs_clearer_imagery`, and `open_review` queues | [triage.py](triage.py) |
| Priority Normalization | 100-pt (`30/30/20/10/10`) scoring normalizing missing inputs (`71/90 -> 78.9/100`) | [scoring.py](scoring.py) |
| Tamper-Evident Ledger | SHA-256 decision hash chain, trigger audit, and 5-case handover manifests | [ledger.py](ledger.py) |
| Handover Exports | JSON + CSP-hardened standalone HTML generation with path-safe stems | [exports.py](exports.py) |
| Runtime & Diagnostics | CPU container runtime, WAL configuration, CORS, latency & memory benchmarks | [runtime.py](runtime.py) / [diagnostics.py](diagnostics.py) |
| Automated QA & Repair | Clean-DB route regression, acceptance suite, and DB reconciliation CLI | [qa_runner.py](qa_runner.py) / [reconcile.py](reconcile.py) |

## Invariants & Guardrails

1. **Temporal & Spatial Separation:** Alert dates (`alerts[].alert_date`) are stored and exposed independently from satellite frame acquisition dates (`frames[A/B/C].acquired`), with strict `A < B < C` ordering and CRS/dimension/transform grid alignment enforced in [validation.py](validation.py).
2. **Never Auto-Dismiss Empty Masks:** Cases with `flagged == 0` under clear imagery remain in `open_review`; cases with `<70%` tile/follow-up visibility or missing `C` stay in `needs_clearer_imagery` (`priority_score = null`).
3. **Uncalibrated Confidence Boundaries:** Ranked cases expose normalized priority (`0–100`) and raw model/change scores (`model_score`), while `calibrated_confidence` stays `null` unless validated calibration data exists (`confidence_available = true`).
4. **Append-Only Decisions & Immutable Snapshots:** SQLite triggers prevent `UPDATE` and `DELETE` across `decisions`, `evidence_snapshots`, and `handover_manifests`. Every review preserves the original reviewer, timestamp, reason, and `evidence_version`.
5. **Data Attribution & Licensing Boundaries:** External datasets (`Copernicus Sentinel-2 L2A`, `GFW / Hansen Global Forest Change`, and `Forest-Change`) retain explicit provenance and split boundaries; benchmark accuracy on `Forest-Change` never implies accuracy on Brazilian alert sites.
