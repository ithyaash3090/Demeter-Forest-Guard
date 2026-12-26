# Demeter - Forest Guard roadmap

[Project overview and team roles](README.md#team-and-responsibilities) · Team Texperts · HLT-EI-13

**First milestone.** An officer can open a case, compare three dated images, record a decision and export the history. Keep this workflow usable with a simple RGB comparison even if model training is unavailable.

The 24-hour window starts **26 December 2026 at 10 PM IST** and ends **27 December at 10 PM IST**. Target a working demo by **10 AM IST on 27 December**. Reserve the remaining 12 hours for fixes, independent testing and submission.

## First-hour handoffs

| Owner | Handoff to | Agree on by 11 PM IST |
| --- | --- | --- |
| **Ithyaash S** | Pranav | Sample responses for the ranked and held queues, case details, decision submission and report export. |
| **Pranav Prasad K** | Bavan and Ithyaash | The BR012, BR021 and BR051 imagery index for Bavan, plus queue labels and report fields for Ithyaash. |
| **Dwaragesh K** | Bavan and Ithyaash | The dimensions and scale of the change map, the decision threshold and how to indicate unavailable confidence. |
| **Bavan Vijaya Raja M K** | Ithyaash and Pranav | One sample case with an ID, three acquisition dates, grid scale, validity masks and overlay paths. |

The proposed FastAPI routes are `GET /api/cases`, `GET /api/cases/{id}`, `POST /api/cases/{id}/decision` and `GET /api/cases/{id}/export`.

## First 12 hours

| Time (IST) | Ithyaash · Backend | Pranav · Product | Dwaragesh · ML | Bavan · Imagery |
| --- | --- | --- | --- | --- |
| **10 PM–midnight** | Define API and SQLite records. | Build the map and queue with sample data. | Audit image groups and permissions. | Align one Sentinel-2 sequence with Rasterio. |
| **Midnight–3 AM** | Group alerts and calculate persistence. | Connect the date switcher and uncertainty panel. | Test RGB difference and train the model if permitted. | Compute NDVI change and cloud masks. |
| **3–6 AM** | Add priority, fire context and reason codes. | Build the score breakdown, dismissal form and history. | Select the threshold and check calibration. | Compare masks with reference data and render heatmaps. |
| **6–8 AM** | Connect evidence, decisions and exports. | Test all five cases against the API. | Measure inference time and held-out errors. | Deliver dated case files and overlays. |
| **8–9 AM** | Test API errors and saved decisions. | Check keyboard access and small screens. | Recheck split integrity and model settings. | Verify dates, coverage and area in the UI. |
| **9–10 AM** | Deploy the API and test on a CPU machine. | Deploy the frontend and record the demo. | Verify metrics, sources and limitations. | Check every hosted layer on a second device. |

### Integration checks led by Ithyaash

- **Midnight** — All four use the same case ID, dates and source labels.
- **3 AM** — An officer can switch dates on one footprint and explain both coverage and persistence.
- **6 AM** — A cloudy case stays unranked. A dismissal requires a reason and preserves the original alert.
- **8 AM** — Reopen a saved case and compare the exported history with the screen. Freeze features and begin final testing.

## Acceptance tests

### Evidence and scoring

- [ ] **Bavan and Ithyaash** verify that A precedes B and B precedes C. Reject misaligned grids. Keep alert dates separate from image acquisition dates. Leave hectares blank without a reliable ground scale.
- [ ] **Ithyaash** groups neighbours within 500 m over 14 days using DBSCAN, retains isolated alerts and counts distinct report dates. Duplicate pins on one date must not inflate priority.
- [ ] **Bavan and Ithyaash** check usable pixels across A and B for the whole tile, then across A and C for the initially flagged pixels. Hold the case if either coverage is unknown or below 70%. An empty initial mask leaves the alert open for review.
- [ ] **Ithyaash and Pranav** show how missing context affects the score. For example, if protected-area status is unknown, show **71/90** as **78.9/100** and flag the missing input. Unknown coverage still blocks ranking.

### Model and interface

- [ ] **Dwaragesh** confirms permission before using Forest-Change. Keep the 25 groups of linked images intact across 232 training, 49 validation and 53 test pairs. Verify that no photograph crosses splits.
- [ ] **Dwaragesh** compares a PyTorch Siamese U-Net with a shared ResNet-34 encoder against RGB difference if feasible. Choose thresholds and fit calibration on validation data only. Report held-out IoU, precision, recall, F1 and false-positive rate. Without validated calibration, display a change score only.
- [ ] **Pranav and Ithyaash** save two successive decisions. Verify that both survive a reload and appear in the JSON and HTML reports with reviewer, time, reason and evidence version.
- [ ] **Pranav** completes a review without a mouse and checks that labels distinguish every queue state without relying on colour.

## Five-minute demo

| Time | Case | What to show |
| --- | --- | --- |
| 0:00–0:50 | BR051 | Compare the fields with the forest edge. Explain why the vegetation drop needs review. |
| 0:50–2:10 | BR012 | Inspect the boundary across three dates, toggle the heatmap and explain a simulated escalation for field verification. |
| 2:10–3:05 | Xingu | Select the cloudy follow-up. Show why the case waits for clearer imagery and has no rank. |
| 3:05–4:05 | BR021 / FG-02 | Group two simulated reports 240 m and six days apart. Select “Change outside the grove” and export the decision history. |
| 4:05–5:00 | Tumucumaque and evaluation | Show where Hansen Global Forest Change recorded no loss through 2024. Explain why this cannot confirm conditions in 2026. Present only measured benchmark results. |

## Hours 12–24

Fix review and export failures first. Verify access from another device, document setup and data permissions, update the AI assistance disclosure and rehearse the walkthrough. Add sites only after the five cases pass. Reserve the final hour for submission and access checks.
