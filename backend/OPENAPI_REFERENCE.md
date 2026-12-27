# Demeter - Forest Guard API — OpenAPI Reference

- **Contract Version:** `1.0.0`
- **OpenAPI SHA-256:** `dae305288841a7e420baaf9badc2495245d4d828689fc6a1053aec26938c5308`
- **Frozen Endpoints:** `21`
- **Component Schemas:** `56`

FastAPI + SQLite triage backend keeping source IDs, alert dates, acquisition dates (A < B < C), and evidence versions distinct. Never auto-dismisses alerts or overwrites prior reviewer decisions.

## API Tag Groups

| Tag | Scope |
| --- | --- |
| `health` | Service liveness and storage readiness probes. |
| `meta` | Frozen API contract metadata and CPU/CORS runtime diagnostics. |
| `clustering` | Spatial-temporal DBSCAN grouping (500 m, 14 days). |
| `cases` | Case listing, ingestion, detail inspection, and queue routing. |
| `decisions` | Append-only human triage decisions and tamper-evident audit ledger. |
| `exports` | Reproducible JSON and CSP-hardened HTML handover reports. |
| `pipeline` | Five-case wiring readiness, handover bundles, and clean-DB QA diagnostics. |

## Endpoints

| Method | Path | Tags | Summary | Status Codes |
| --- | --- | --- | --- | --- |
| `POST` | `/api/alerts/external/import` | `clustering` | Reconcile INPE DETER, GLAD, or RADD alerts idempotently with revision history | 200, 422 |
| `POST` | `/api/alerts/group` | `clustering` | Cluster alerts via spatial-temporal DBSCAN (500 m, 14 days) | 200, 422 |
| `GET` | `/api/cases` | `cases` | List cases partitioned into ranked, needs_clearer_imagery, and open_review queues | 200, 400, 422 |
| `POST` | `/api/cases/ingest` | `cases` | Ingest and validate a three-date case payload with grid alignment checks | 201, 422 |
| `GET` | `/api/cases/{case_id}` | `cases` | Inspect full case evidence, priority breakdown, timeline, and decisions | 200, 404, 422 |
| `POST` | `/api/cases/{case_id}/decision` | `decisions` | Append a reviewer decision without overwriting prior history or evidence | 201, 404, 409, 422 |
| `GET` | `/api/cases/{case_id}/decisions` | `decisions` | Fetch chronological append-only decision history and evidence snapshots | 200, 404, 422 |
| `GET` | `/api/cases/{case_id}/export` | `exports` | Export reproducible JSON or standalone HTML handover report | 200, 404, 422 |
| `GET` | `/api/cases/{case_id}/external-alerts` | `clustering` | Read reconciled INPE DETER, GLAD, and RADD external alerts for a case | 200, 422 |
| `GET` | `/api/cases/{case_id}/feedback` | `decisions` | List reviewer corrections kept strictly separate from training labels | 200, 422 |
| `POST` | `/api/cases/{case_id}/feedback` | `decisions` | Record reviewer impression separate from ML training labels | 201, 404, 422 |
| `GET` | `/api/cases/{case_id}/ledger` | `decisions` | Inspect tamper-evident SHA-256 decision chain and SQLite triggers | 200, 404, 422 |
| `GET` | `/api/cases/{case_id}/predictions` | `cases` | List stored model predictions separately from imagery observations | 200, 422 |
| `POST` | `/api/cases/{case_id}/predictions` | `cases` | Attach a versioned model prediction without altering imagery evidence or decisions | 201, 404, 409, 422 |
| `GET` | `/api/cases/{case_id}/receipts` | `decisions` | Verify immutable chained cryptographic receipts for case decisions | 200, 404, 422 |
| `GET` | `/api/meta/contract` | `meta` | Inspect frozen API contract and OpenAPI SHA-256 digest | 200 |
| `GET` | `/api/meta/diagnostics` | `meta` | Inspect CPU runtime, CORS origins, and SQLite footprint | 200 |
| `GET` | `/api/pipeline/checkpoints` | `pipeline` | List immutable database replication and blob sync checkpoints | 200 |
| `POST` | `/api/pipeline/checkpoints` | `pipeline` | Record an immutable database sync checkpoint watermark | 201, 422 |
| `GET` | `/api/pipeline/five-cases` | `pipeline` | Verify readiness of all five evaluation demo cases | 200 |
| `GET` | `/api/pipeline/handover-bundle` | `pipeline` | Generate verified SHA-256 manifest bundle across the five demo cases | 200, 404 |
| `GET` | `/api/pipeline/operations-status` | `pipeline` | Check resumable feed refresh cursors, blocked feeds, and stale-feed alerts | 200, 422 |
| `GET` | `/api/pipeline/qa-report` | `pipeline` | Run clean-DB multi-route regression checks using independent fixtures | 200, 422 |
| `GET` | `/api/pipeline/rehearsal-readiness` | `pipeline` | Verify deterministic demo DB reset and 5-case live walkthrough stability | 200, 422 |
| `GET` | `/api/pipeline/release-signoff` | `pipeline` | Verify all 7 phases, 28 backend task gates, and record release sign-off | 200, 422 |
| `GET` | `/api/pipeline/startup-audit` | `pipeline` | Verify dependency lock bounds, AST hygiene, and reproducible cold startup | 200 |
| `GET` | `/api/pipeline/stress-report` | `pipeline` | Stress-test DBSCAN clustering and multi-site ranking stability after 5 cases pass | 200, 422 |
| `GET` | `/api/pipeline/submission-audit` | `pipeline` | Verify README, ROADMAP, deployment configs, URLs, and Team Texperts metadata | 200 |
| `GET` | `/health` | `health` | Check backend liveness | 200 |

## Standard Error Envelope (`400`, `404`, `409`, `422`, `500`)

All API errors emit a uniform JSON structure (`status`, `error_code`, `message`, `detail`, `path`, `errors`) defined in [error_handlers.py](error_handlers.py).
