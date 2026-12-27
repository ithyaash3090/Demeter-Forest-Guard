# Demeter - Forest Guard Roadmap

[Project overview and team roles](README.md#team-members-lead--roles) · **Team Texperts** · **HLT-EI-13** · **Environmental Innovation**

**Team Lead:** **Ithyaash S**
**Team Members:** **Ithyaash S** (Team Lead & Backend) · **Pranav Prasad K** (Product, Frontend & Demo) · **Dwaragesh K** (Machine Learning & Calibration) · **Bavan Vijaya Raja M K** (Geospatial Analysis & Imagery)

**First milestone.** An officer can open a case, compare three dated images, record a decision and export the history. Keep this workflow usable with a simple RGB comparison even if model training is unavailable.

The 24-hour window starts **26 December 2026 at 10 PM IST** and ends **27 December at 10 PM IST**. Target a working demo by **10 AM IST on 27 December**. Reserve the remaining 12 hours for fixes, independent testing and submission.

---

[Additional feature deliveries](#additional-feature-deliveries) · [ML phase records](#ml-phase-records) · [How to use the six tools](README.md#field-and-review-tools)

## PR & Task Structure (7 Phases × 4 Tasks × 4 Members)

- **7 Phases total**, covering architecture setup through final submission sign-off.
- **4 Tasks per Phase**, executed concurrently across all four roles.
- **1 PR per Task per Member:** Every member opens **1 dedicated PR for each of the 4 tasks** in a phase (**4 PRs per member per phase** · **16 PRs per phase** · **28 PRs per member** across all 7 phases · **112 PRs total**).
- **Recommended branch & PR naming:** `phase-<P>/task-<T>/<member>` and `[P<P>-T<T>][<Member>] <summary>` (e.g., `[P1-T1][Ithyaash] Define SQLite schema and FastAPI case contracts`).

### Required CI Checks & Open Merge Rule

Every PR targeting `main` must pass all three checks defined in [ci-checks.yml](.github/workflows/ci-checks.yml) before merging:

1. **Budget Quality Check** — Enforces per-file (`5 MB`), PR payload (`20 MB`), repo (`100 MB`), file-count (`150`), and non-lockfile line (`8,000`) budgets, and blocks committed caches/secrets (`node_modules`, `.venv`, `__pycache__`, `.env`, keys).
2. **CI Quality Check** — Validates conflict markers, JSON/YAML syntax, relative Markdown links, Python compilation/lint/tests, and frontend lint/typecheck/test/build when present.
3. **Merge to Main CI Check** — Runs only after both checks above succeed; verifies the PR is not a draft/WIP and performs a conflict-free trial merge against `origin/main`.
- **Merge permissions:** Once all three CI checks thoroughly pass, **anyone on the team can merge into `main`** (0 required reviewer approvals; no merge-actor restrictions).

---

## First-hour handoffs

| Owner | Handoff to | Agree on by 11 PM IST |
| --- | --- | --- |
| **Ithyaash S** *(Team Lead & Backend)* | Pranav | Sample responses for the ranked and held queues, case details, decision submission and report export. |
| **Pranav Prasad K** *(Product, Frontend & Demo)* | Bavan and Ithyaash | The BR012, BR021 and BR051 imagery index for Bavan, plus queue labels and report fields for Ithyaash. |
| **Dwaragesh K** *(ML & Calibration)* | Bavan and Ithyaash | The dimensions and scale of the change map, the decision threshold and how to indicate unavailable confidence. |
| **Bavan Vijaya Raja M K** *(Geospatial & Imagery)* | Ithyaash and Pranav | One sample case with an ID, three acquisition dates, grid scale, validity masks and overlay paths. |

The proposed FastAPI routes are `GET /api/cases`, `GET /api/cases/{id}`, `POST /api/cases/{id}/decision` and `GET /api/cases/{id}/export`.

---

## Imagery handoffs across the seven phases

**Bavan owns the evidence an officer sees on the map.** Pranav provides the site index and checks the displayed layers. Ithyaash consumes the case files and applies the ranking rules. Dwaragesh returns a change map on the same grid. A visible difference alone cannot establish illegal logging.

| Phase | Imagery deliverable | Acceptance check |
| --- | --- | --- |
| 1 | A reproducible Xingu sample, plus a cloudy alternative | Compare the same footprint on three dates. Resolve every preview and mask from the case manifest. |
| 2 | NDVI differences, visibility and change boundaries | Count only pixels visible on both dates. Check 69% and 70% coverage separately. Leave hectares blank without a reliable scale. |
| 3 | Five cases with heatmaps, fire context and protected-area evidence | Keep unknown context distinct from zero detections. Flag the cloudy Xingu follow-up for a clearer image. |
| 4 | Versioned assets for the API and UI | Reopen an exported case and verify that dates, bounds and file hashes still match. |
| 5 | Independent checks on a second device | Compare the displayed values with a direct raster count. Check missing C and empty initial masks. |
| 6 | Corrections, attribution and known limits | Document any residual alignment error and the 2024 cutoff for Hansen loss data. |
| 7 | Final imagery handoff | Rehearse layer switching and verify that every hosted asset and credit is available to reviewers. |

**Site identity matters.** The current team installer indexes Xingu as `para_hotspot_xingu`. Use that ID through the API and UI. For BR051, BR012 and BR021 use the [shared site index](frontend/src/sites.json). Match the date, sensor and tile, retaining the original label alongside the catalog identifier. Keep their July observations separate from the four installer sites.

## 7-Phase Execution Roadmap

### Phase 1: Foundation, Contracts & Baseline Setup *(26 Dec, 10:00 PM – 12:00 AM IST)*

**Imagery checkpoint.** BR051 uses 12 July 2023, 21 July 2024 and 21 July 2025. The 256 × 256 crop at 10 m reproduces the vegetation shares in the README. Keep this inferred footprint separate from the wider context view. See the [handoff instructions](imagery/PHASE1.md).

For the first Xingu run, A is 12 August 2025 and B is 14 September 2026. Compare C on 26 September 2026 with the cloudy alternative on 8 December 2026. Both use a 512 × 512 grid at 10 m in EPSG:32722. Confirm the original scene IDs before comparing repeat runs because the live catalog may change. The acquisition dates do not establish an independent report date.

**Integration check (Midnight, led by Ithyaash):** All four members use the same case ID, dates and source labels.

| Task | Ithyaash S *(PR 1–4)* · Backend & Lead | Pranav Prasad K *(PR 1–4)* · Frontend | Dwaragesh K *(PR 1–4)* · ML | Bavan Vijaya Raja M K *(PR 1–4)* · Imagery |
| --- | --- | --- | --- | --- |
| **P1-T1: Schemas & Contracts** | `[P1-T1]` Define SQLite schema, FastAPI app skeleton and case/decision JSON contracts. | `[P1-T1]` Scaffold React + Leaflet project and shared BR012/BR021/BR051 site index types. | `[P1-T1]` Audit Forest-Change & JL1-CD-Trees permissions and define ML config schema. | `[P1-T1]` Define Sentinel-2 grid metadata schema, A/B/C acquisition contract and tile manifest. |
| **P1-T2: Ingestion Baseline** | `[P1-T2]` Implement SQLite DB initialization, seed loader and `GET /api/cases` stub. | `[P1-T2]` Build base Leaflet map viewport, site selector and sample case list component. | `[P1-T2]` Implement dataset loader keeping 25 linked groups across 232/49/53 splits isolated. | `[P1-T2]` Align one Sentinel-2 multi-date sequence (A, B, C) using Rasterio. |
| **P1-T3: Triage Primitives** | `[P1-T3]` Implement `GET /api/cases/{id}` returning observation dates and source alert metadata. | `[P1-T3]` Build ranked vs. held queue layout and case detail panel with sample data. | `[P1-T3]` Implement RGB difference baseline change detector and raw change score output. | `[P1-T3]` Generate initial cloud/validity masks and export aligned raster preview tiles. |
| **P1-T4: Phase 1 Checkpoint** | `[P1-T4]` Add contract tests confirming shared case IDs, dates and source labels across modules. | `[P1-T4]` Align frontend state with agreed queue labels and report export field names. | `[P1-T4]` Publish change-map dimensions, scale contract and unavailable-confidence flag. | `[P1-T4]` Deliver complete sample case bundle (ID, 3 dates, scale, masks, overlay paths). |

- [x] Phase 1 PRs completed: Ithyaash (4/4) · Pranav (4/4) · Dwaragesh (4/4) · Bavan (4/4: #6, #7, #8, #9)

---

### Phase 2: Core Triage Engine, Imagery Masks & UI Controls *(27 Dec, 12:00 AM – 3:00 AM IST)*

**Integration check (3 AM, led by Ithyaash):** An officer can switch dates on one footprint and explain both coverage and persistence.

| Task | Ithyaash S *(PR 5–8)* · Backend & Lead | Pranav Prasad K *(PR 5–8)* · Frontend | Dwaragesh K *(PR 5–8)* · ML | Bavan Vijaya Raja M K *(PR 5–8)* · Imagery |
| --- | --- | --- | --- | --- |
| **P2-T1: Alert Clustering** | `[P2-T1]` Implement DBSCAN alert grouping (500 m, 14 days), preserving lone alerts and distinct dates. | `[P2-T1]` Render grouped source IDs, report dates and cluster markers on the Leaflet map. | `[P2-T1]` Map alert cluster footprints to model inference bounding boxes and patch grid coords. | `[P2-T1]` Compute NDVI change layers across baseline A, observation B and follow-up C. |
| **P2-T2: Coverage & Persistence** | `[P2-T2]` Implement A∩B tile coverage, A∩C flagged persistence and `<70%` hold rule. | `[P2-T2]` Build uncertainty & evidence panel displaying coverage, persistence and confidence separately. | `[P2-T2]` Implement PyTorch Siamese U-Net (shared ResNet-34) training/eval pipeline if permitted. | `[P2-T2]` Produce pixel-level cloud/shadow masks and usable-pixel coverage stats per date. |
| **P2-T3: Multi-Date Inspection** | `[P2-T3]` Expose image acquisition vs. alert dates and coverage breakdowns in `GET /api/cases/{id}`. | `[P2-T3]` Implement A/B/C date switcher and layer toggles (imagery, cloud, outline, heatmap, fire). | `[P2-T3]` Generate change-score maps from Siamese U-Net and RGB difference for side-by-side comparison. | `[P2-T3]` Generate geo-aligned change outlines and overlay PNG/GeoJSON assets for A, B and C. |
| **P2-T4: Phase 2 Checkpoint** | `[P2-T4]` Add tests verifying A < B < C order enforcement and misaligned-grid rejection. | `[P2-T4]` Verify switching A/B/C dates on one footprint updates coverage & persistence explanations. | `[P2-T4]` Validate model vs. RGB-diff output alignment against Bavan's raster dimensions. | `[P2-T4]` Enforce ground-scale verification and leave hectares blank when scale is unreliable. |

- [x] Phase 2 PRs completed: Ithyaash (4/4) · Pranav (4/4 tasks, #18, #19, #38) · Dwaragesh (4/4) · Bavan (4/4: #28, #29, #30, #31)

---

### Phase 3: Priority Scoring, Calibration & Reviewer Decisions *(27 Dec, 3:00 AM – 6:00 AM IST)*

**Integration check (6 AM, led by Ithyaash):** A cloudy case stays unranked; a dismissal requires a reason and preserves the original alert.

| Task | Ithyaash S *(PR 9–12)* · Backend & Lead | Pranav Prasad K *(PR 9–12)* · Frontend | Dwaragesh K *(PR 9–12)* · ML | Bavan Vijaya Raja M K *(PR 9–12)* · Imagery |
| --- | --- | --- | --- | --- |
| **P3-T1: Priority & Context** | `[P3-T1]` Implement 100-pt priority score (30/30/20/10/10) with missing-input normalization (e.g., 71/90 → 78.9/100). | `[P3-T1]` Build score breakdown view highlighting individual point contributions and missing inputs. | `[P3-T1]` Select validation-only thresholds and fit probability calibration (or uncalibrated fallback). | `[P3-T1]` Compute protected-area overlap flags and nearby fire detection context layers. |
| **P3-T2: Queue Gating** | `[P3-T2]` Route missing follow-up or `<70%` coverage to **Needs clearer imagery**; keep empty masks open. | `[P3-T2]` Separate ranked queue from **Needs clearer imagery** using non-color state labels. | `[P3-T2]` Add confidence-availability flag so uncalibrated runs display change score only. | `[P3-T2]` Compare masks against reference data and flag cloudy follow-up tiles (e.g., Xingu). |
| **P3-T3: Decision Workflow** | `[P3-T3]` Implement `POST /api/cases/{id}/decision` (escalate, monitor, request image, dismiss + reason). | `[P3-T3]` Build dismissal & decision form requiring a reason while preserving the original alert. | `[P3-T3]` Attach model version, threshold and calibration provenance tags to inference outputs. | `[P3-T3]` Render styled change heatmaps and boundary overlays for all priority demo sites. |
| **P3-T4: Phase 3 Checkpoint** | `[P3-T4]` Test cloudy unranked gating and verify duplicate same-day pins do not inflate priority. | `[P3-T4]` Build decision history timeline showing reviewer, timestamp, reason and evidence version. | `[P3-T4]` Report held-out IoU, precision, recall, F1 and false-positive rate on test split. | `[P3-T4]` Package BR051, BR012, Xingu, BR021/FG-02 and Tumucumaque imagery bundles for API. |

- [x] Phase 3 PRs completed: Ithyaash (4/4) · Pranav (4/4 tasks, #40, #42, #43) · Dwaragesh (4/4) · Bavan (4/4: #82, #83, #84, #85)

---

### Phase 4: End-to-End Integration, Exports & Case Readiness *(27 Dec, 6:00 AM – 8:00 AM IST)*

**Integration check (8 AM, led by Ithyaash):** Reopen a saved case and compare exported history with the screen; freeze features.

| Task | Ithyaash S *(PR 13–16)* · Backend & Lead | Pranav Prasad K *(PR 13–16)* · Frontend | Dwaragesh K *(PR 13–16)* · ML | Bavan Vijaya Raja M K *(PR 13–16)* · Imagery |
| --- | --- | --- | --- | --- |
| **P4-T1: Handover Exports** | `[P4-T1]` Implement `GET /api/cases/{id}/export` generating JSON and HTML handover reports. | `[P4-T1]` Wire HTML/JSON report export triggers and preview modal in case detail view. | `[P4-T1]` Embed model vs. RGB-diff benchmark metadata and limitation notices for exports. | `[P4-T1]` Attach layer provenance, acquisition timestamps and coverage/area metadata to payloads. |
| **P4-T2: Five-Case Wiring** | `[P4-T2]` Connect evidence ingestion, priority scoring, decisions and exports across all 5 cases. | `[P4-T2]` Test BR051, BR012, Xingu, BR021/FG-02 and Tumucumaque live against FastAPI. | `[P4-T2]` Measure CPU inference time and catalog held-out error patterns on test pairs. | `[P4-T2]` Deliver verified dated case files, cloud masks, outlines and heatmaps for all 5 cases. |
| **P4-T3: Multi-Decision Safety** | `[P4-T3]` Ensure successive decisions append in SQLite without overwriting prior history or evidence. | `[P4-T3]` Verify two successive saved decisions survive page reload and display in full order. | `[P4-T3]` Verify deterministic inference and calibration outputs across repeated snapshot runs. | `[P4-T3]` Verify overlay paths and spatial bounds remain stable across case reloads and exports. |
| **P4-T4: Feature Freeze** | `[P4-T4]` Freeze API schemas and run full backend integration test suite. | `[P4-T4]` Compare exported HTML/JSON decision history field-by-field against on-screen state. | `[P4-T4]` Freeze model checkpoint, thresholds and validated evaluation metrics table. | `[P4-T4]` Freeze geospatial asset bundle and verify checksums/paths for all demo overlays. |

- [x] Phase 4 PRs completed: Ithyaash (4/4) · Pranav (4/4) · Dwaragesh (4/4) · Bavan (4/4: #87, #102, #103, #104)

---

### Phase 5: Verification, Accessibility & Deployment *(27 Dec, 8:00 AM – 10:00 AM IST)*

**Target Milestone (10 AM IST):** Working hosted demo ready for all five cases and full acceptance criteria verified.

| Task | Ithyaash S *(PR 17–20)* · Backend & Lead | Pranav Prasad K *(PR 17–20)* · Frontend | Dwaragesh K *(PR 17–20)* · ML | Bavan Vijaya Raja M K *(PR 17–20)* · Imagery |
| --- | --- | --- | --- | --- |
| **P5-T1: Error Hardening** | `[P5-T1]` Test API validation errors (400/404/422), missing reasons and malformed date orders. | `[P5-T1]` Add UI error banners, loading states and graceful fallbacks for missing imagery/API. | `[P5-T1]` Recheck split integrity (zero image leakage) and verify uncalibrated score guardrails. | `[P5-T1]` Test edge tiles (missing C date, heavy cloud cover, empty initial mask, unknown scale). |
| **P5-T2: Access & Usability** | `[P5-T2]` Verify API CORS, latency and memory footprint on a CPU-only machine. | `[P5-T2]` Complete full mouse-free keyboard review and verify small-screen & non-color labels. | `[P5-T2]` Document CPU runtime metrics, model settings and dataset license boundaries. | `[P5-T2]` Cross-check UI dates, coverage percentages and area displays against raw rasters. |
| **P5-T3: Hosted Deployment** | `[P5-T3]` Deploy FastAPI + SQLite service and verify persistent storage across restarts. | `[P5-T3]` Deploy production frontend and verify end-to-end flows in a clean browser session. | `[P5-T3]` Verify published metrics, source citations (Copernicus, GFW, Forest-Change) and limits. | `[P5-T3]` Verify every hosted imagery layer, mask, outline and heatmap on a second device. |
| **P5-T4: 10 AM Demo Sign-Off** | `[P5-T4]` Run automated acceptance test suite for clustering, gating, scoring and exports. | `[P5-T4]` Record baseline 5-minute demo walkthrough covering all five evaluation cases. | `[P5-T4]` Audit demo materials to confirm only measured benchmark results are cited. | `[P5-T4]` Sign off on visual fidelity and alignment of all five hosted cases. |

- [x] Phase 5 PRs completed: Ithyaash (4/4, acceptance suite & restart persistence verified) · Pranav (4/4, hosted saves and exports verified) · Dwaragesh ([shared PRs](#ml-phase-records)) · Bavan (4/4: #105, #107, #127, #128)

---

### Phase 6: Independent Testing, Bug Fixes & Documentation *(27 Dec, 10:00 AM – 6:00 PM IST)*

| Task | Ithyaash S *(PR 21–24)* · Backend & Lead | Pranav Prasad K *(PR 21–24)* · Frontend | Dwaragesh K *(PR 21–24)* · ML | Bavan Vijaya Raja M K *(PR 21–24)* · Imagery |
| --- | --- | --- | --- | --- |
| **P6-T1: Failure Fixes** | `[P6-T1]` Resolve edge-case bugs in decision persistence, priority normalization or exports. | `[P6-T1]` Fix UI layout, map zoom/pan sync or keyboard-focus bugs from testing. | `[P6-T1]` Resolve calibration edge cases, threshold mismatches or metric formatting issues. | `[P6-T1]` Fix misaligned overlays, mask artifacts or stale tile caching issues. |
| **P6-T2: Independent QA** | `[P6-T2]` Execute clean-DB regression tests with independent fixtures across all API routes. | `[P6-T2]` Perform cross-browser and second-device independent UI triage verification. | `[P6-T2]` Run independent verification script checking split isolation and metric reproducibility. | `[P6-T2]` Audit Tumucumaque Hansen GFC 2024 baseline vs. 2026 imagery interpretation limits. |
| **P6-T3: Docs & Permissions** | `[P6-T3]` Finalize backend setup instructions, OpenAPI docs and architecture overview. | `[P6-T3]` Update user guide, demo script annotations and walkthrough documentation. | `[P6-T3]` Publish model card, data permissions summary and benchmark scope limitations. | `[P6-T3]` Document Sentinel-2 preprocessing steps, Copernicus attribution and geospatial limits. |
| **P6-T4: Extended Sites** | `[P6-T4]` Stress-test clustering and ranking stability with additional sites after 5 cases pass. | `[P6-T4]` Verify queue scrolling/filtering and responsiveness with expanded site counts. | `[P6-T4]` Check model vs. RGB-diff consistency on expanded sites without extrapolating labels. | `[P6-T4]` Add optional extra site overlays only after all five primary demo cases pass cleanly. |

- [x] Phase 6 PRs completed: Ithyaash (4/4, bugfixes, clean-DB QA, docs/OpenAPI & stress suite verified) · Pranav (4/4, Windows and Linux verified, physical mobile testing pending) · Dwaragesh ([shared PRs](#ml-phase-records)) · Bavan (4/4: #130, #131, #133, #134)

---

### Phase 7: Final Rehearsal, Submission & Sign-Off *(27 Dec, 6:00 PM – 10:00 PM IST)*

| Task | Ithyaash S *(PR 25–28)* · Backend & Lead | Pranav Prasad K *(PR 25–28)* · Frontend | Dwaragesh K *(PR 25–28)* · ML | Bavan Vijaya Raja M K *(PR 25–28)* · Imagery |
| --- | --- | --- | --- | --- |
| **P7-T1: Repo Hygiene** | `[P7-T1]` Lock backend dependencies, verify reproducible startup and clean backend code. | `[P7-T1]` Verify clean production frontend build and remove temporary mock stubs. | `[P7-T1]` Pin ML dependencies and verify reproducible evaluation scripts. | `[P7-T1]` Optimize raster/overlay bundle sizes and clean geospatial processing scripts. |
| **P7-T2: Demo Rehearsal** | `[P7-T2]` Verify deterministic demo DB reset and live backend stability before rehearsal. | `[P7-T2]` Lead timed 5-minute walkthrough rehearsal across all 5 cases with live exports. | `[P7-T2]` Finalize talking points on Siamese U-Net vs. RGB diff and evaluation caveats. | `[P7-T2]` Verify live imagery date-switching and heatmap legibility during rehearsal. |
| **P7-T3: Submission Audit** | `[P7-T3]` Verify `README.md`, `ROADMAP.md`, live URLs and Team Texperts (`HLT-EI-13`) metadata. | `[P7-T3]` Verify final demo recording, exported HTML/JSON samples and public access links. | `[P7-T3]` Verify AI assistance disclosure, model citations and benchmark accuracy. | `[P7-T3]` Verify external device access to hosted tiles, masks and Copernicus attribution. |
| **P7-T4: Final Sign-Off** | `[P7-T4]` Tag release, confirm all 28 PRs/member across 7 phases and complete final submission. | `[P7-T4]` Confirm deployed frontend health check and sign off on demo readiness. | `[P7-T4]` Confirm final ML evaluation and dataset compliance sign-off. | `[P7-T4]` Confirm final geospatial pipeline and imagery attribution sign-off. |

- [x] Phase 7 PRs completed: Ithyaash (4/4, backend lock, rehearsal reset, submission audit & release sign-off verified) · Pranav (4/4, [frontend signed off](REVIEW_GUIDE.md#frontend-release-check)) · Dwaragesh ([shared PRs](#ml-phase-records)) · Bavan (4/4: #139, #140, #141, #142)

---

## Additional feature deliveries

**Owner** · Dwaragesh K. All six commits were pushed to GitHub. They are outside the original 28 task slots per member. See the [README walkthrough](README.md#field-and-review-tools) for usage and data handling.

| Feature and commit | Git branch | Entry points relative to the repository root | Focused checks |
| --- | --- | --- | --- |
| Forest monitoring analytics [92ba182](https://github.com/ithyaash3090/Demeter-Forest-Guard/commit/92ba182a044fb684fabac77d9b96ee2fc6ab4948) | `feature/dwaragesh/forest-monitoring-analytics` | `frontend/src/Analytics.tsx`, `frontend/src/monitoring.ts` | 2 passed in `Analytics.test.tsx` |
| Field visit planner [9f11ceb](https://github.com/ithyaash3090/Demeter-Forest-Guard/commit/9f11ceb3d0836a79162e5b01d65f204d1d2c3de1) | `feature/field-visit-planner` | `frontend/src/VisitPlanner.tsx`, `frontend/src/visits.ts` | 5 passed across `visits.test.ts` and `VisitPlanner.test.tsx` |
| Offline field evidence [cc89050](https://github.com/ithyaash3090/Demeter-Forest-Guard/commit/cc890509d91c3aea138a37d6c4c6ef203eee960a) | `feature/dwaragesh/field-evidence-followup-privacy` | `frontend/src/field-evidence/FieldKit.tsx`, `inspection.html` in the same folder | TypeScript passed. Offline capture and recovery still need a device check. |
| Follow-up reminders [154cbaa](https://github.com/ithyaash3090/Demeter-Forest-Guard/commit/154cbaa931e398efcafda7cb22f193a4891c3217) | `feature/dwaragesh/field-evidence-followup-privacy` | `frontend/src/followup/FollowUpCenter.tsx`, `schedule.ts` in the same folder | 2 passed in `schedule.test.ts` |
| Privacy-reduced reports [25c145b](https://github.com/ithyaash3090/Demeter-Forest-Guard/commit/25c145b1f8fb0251b04d33b4dd8079a1aaabf395) | `feature/dwaragesh/field-evidence-followup-privacy` | `privacy/report.py` | 4 passed in `tests/test_privacy_report.py` with Python UTF-8 mode |
| Case handover comparison [6da6284](https://github.com/ithyaash3090/Demeter-Forest-Guard/commit/6da6284252685b2d6ddcf96e6ce32bf52866a569) | `feature/dwaragesh/handover-comparison` | `scripts/compare_handovers.py` | 4 passed in `tests/test_compare_handovers.py` |

### Integration checks still open

The hosted review workspace now opens on the map and queue. Planner, analytics, field kit and reminder checks apply only to their separate implementations.
- [ ] On a phone, open the downloaded inspection form offline, save a photo, reopen the form and export the entry. Repeat with GPS permission denied.
- [ ] Save a new decision, refresh reminders and confirm that the previous reminder disappears. Check calendar import separately.
- [ ] Compare two original exports, then generate a separate public copy. Check that names, notes and exact coordinates are absent before sharing.

## ML phase records

Dwaragesh K's merged work is grouped below by the task IDs in the PR titles. Some later PRs cover tasks in several phases. The totals in the [tracking summary](#pr-tracking-summary) are planning targets.

| Phase | Merged PRs in task order (T1 through T4) | Work covered |
| --- | --- | --- |
| 1 | [#20](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/20), [#27](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/27), [#24](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/24), [#26](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/26) | Dataset permissions, isolated groups, RGB baseline and map contract |
| 2 | [#35](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/35), [#36](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/36), [#39](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/39), [#41](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/41) | Inference patches, Siamese U-Net, detector comparison and alignment |
| 3 | [#44](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/44), [#45](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/45), [#46](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/46), [#56](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/56) | Validation thresholds, confidence labels, provenance and held-out evaluation |
| 4 | [#58](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/58), [#59](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/59), [#57](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/57), [#60](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/60) | Exported benchmarks, CPU measurements, replay checks and frozen settings |
| 5 | [#68](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/68), [#70](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/70), [#70](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/70), [#72](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/72) | Evaluation output, model documentation, citations and release audit |
| 6 | [#68](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/68), [#69](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/69), [#70](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/70), [#71](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/71) | Evaluation checks, CPU parity, dataset limits and expanded-site consistency |
| 7 | [#72](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/72), [#73](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/73), [#70](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/70), [#72](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/72) | Dependency pins, demo notes, disclosures and compliance checks |

Additional merged work covers dependency alignment ([#74](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/74)), three-date RGB persistence ([#75](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/75)), handover verification ([#76](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/76)) and held-out error review ([#78](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/78)). The [model card](ml/MODEL_CARD.md) and [dataset audit](ml/DATASET_PERMISSIONS.md) describe what the 53 held-out test pairs can establish. These results do not establish accuracy on Brazilian demo sites.

## PR Tracking Summary

This snapshot includes the merge of #107. The totals count PRs merged into main. The phase count tracks assigned tasks, including work delivered through shared PRs. See the [imagery verification record](imagery/SIGNOFF.md) for the five-site scope and device limits.

| Member | Role | Planned Target | Merged PRs | Open PRs | Phase Task Status |
| --- | --- | --- | ---: | ---: | --- |
| **Ithyaash S** | Team Lead & Backend | **28 PRs** (4/phase × 7 phases) | **31** | 0 | Phases 1–7 complete (**28/28** + #97, #116, #138; `v1.0.0` tagged) |
| **Pranav Prasad K** | Product, Frontend & Demo | **28 PRs** (4/phase × 7 phases) | **35** | 0 | Phases 1–7 complete (`4/4` per phase + 102-site UI; mobile device check pending) |
| **Dwaragesh K** | Machine Learning & Calibration | **28 PRs** (4/phase × 7 phases) | **32** | 0 | Phases 1–7 complete (incl. shared PRs + ML/field tools) |
| **Bavan Vijaya Raja M K** | Geospatial Analysis & Imagery | **28 PRs** (4/phase × 7 phases) | **29** | 0 | Phases 1–7 complete (**28/28** plus repository setup in #1) |
| **Team Total (Team Texperts)** | **4 Members** | **112 PRs** (16/phase × 7 phases) | **127** | **0** | **112/112** phase task slots merged |

---

## Acceptance tests

### Evidence and scoring

- [x] **Bavan and Ithyaash** verify that A precedes B and B precedes C. Reject misaligned grids. Keep alert dates separate from image acquisition dates. Leave hectares blank without a reliable ground scale.
- [x] **Ithyaash** groups neighbours within 500 m over 14 days using DBSCAN, retains isolated alerts and counts distinct report dates. Duplicate pins on one date must not inflate priority.
- [x] **Bavan and Ithyaash** check usable pixels across A and B for the whole tile, then across A and C for the initially flagged pixels. Hold the case if either coverage is unknown or below 70%. An empty initial mask leaves the alert open for review.
- [x] **Ithyaash and Pranav** show how missing context affects the score. For example, if protected-area status is unknown, show **71/90** as **78.9/100** and flag the missing input. Unknown coverage still blocks ranking.

### Model and interface

- [x] **Dwaragesh** confirms permission before using Forest-Change. Keep the 25 groups of linked images intact across 232 training, 49 validation and 53 test pairs. Verify that no photograph crosses splits.
- [x] **Dwaragesh** compares a PyTorch Siamese U-Net with a shared ResNet-34 encoder against RGB difference if feasible. Choose thresholds and fit calibration on validation data only. Report held-out IoU, precision, recall, F1 and false-positive rate. Without validated calibration, display a change score only.
- [x] **Pranav and Ithyaash** save two successive decisions. Verify that both survive a reload and appear in the JSON and HTML reports with reviewer, time, reason and evidence version.
- [x] **Pranav** completes a review without a mouse and checks that labels distinguish every queue state without relying on colour.

## Five-minute demo

Use the [presenter notes](REVIEW_GUIDE.md#five-minute-presenter-notes) for the screen actions and the limits to explain at each transition.

| Time | Case | What to show |
| --- | --- | --- |
| 0:00–0:50 | BR051 | Compare the fields with the forest edge. Explain why the vegetation drop needs review. |
| 0:50–2:10 | BR012 | Inspect the boundary across three dates, toggle the heatmap and explain a simulated escalation for field verification. |
| 2:10–3:05 | Xingu | Select the cloudy follow-up. Show why the case waits for clearer imagery and has no rank. |
| 3:05–4:05 | BR021 / FG-02 | Group two simulated reports 240 m and six days apart. Select “Change outside the grove” and export the decision history. |
| 4:05–5:00 | Tumucumaque and evaluation | Show where Hansen Global Forest Change recorded no loss through 2024. Explain why this cannot confirm conditions in 2026. Present only measured benchmark results. |

## Hours 12–24

Fix review and export failures first. Verify access from another device, document setup and data permissions, update the AI assistance disclosure and rehearse the walkthrough. Add sites only after the five cases pass. Reserve the final hour for submission and access checks.
