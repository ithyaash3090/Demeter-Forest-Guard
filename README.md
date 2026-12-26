# Demeter - Forest Guard

**Team Texperts · HLT-EI-13 · Forest-cover alert triage**

HyperLearningTech Winter Hackathon ’26 · Environmental Innovation

**Which alerts warrant a field visit?** Demeter will help forest officers compare satellite images, see whether a change persists and record why they chose to investigate, wait or dismiss an alert.

At **BR051 in Brazil**, the share of pixels classified as vegetation fell from **95.3%** in July 2023 to **15.2%** in July 2025. The fields turned brown while the forest edge remained visible. The vegetation class includes crops and grass. An officer needs to see *where* the change occurred before sending a team.

This is the proposed workflow. The [build roadmap](ROADMAP.md) lists each team member’s handoffs, milestones and acceptance tests.

## Team and responsibilities

| Team member | Responsibilities | Why this matters |
| --- | --- | --- |
| **Ithyaash S** | **Team lead and backend.** Owns alert grouping, scoring, FastAPI, SQLite and integration. | Officers can see why a case ranks highly and recover every earlier decision. |
| **Pranav Prasad K** | **Product, frontend and demo.** Builds the React and Leaflet map, queues, image controls and report export. Leads the walkthrough. | Officers can check the original images, explain a decision and hand the case to a colleague. |
| **Dwaragesh K** | **Machine learning and calibration.** Compares a Siamese U-Net with RGB difference and tests on held-out images. | Reviewers can see what the model misses and when a confidence percentage is justified. |
| **Bavan Vijaya Raja M K** | **Geospatial analysis and imagery.** Owns the [three-date imagery handoff](#bavans-imagery-plan), valid-pixel masks, coverage checks and overlays. | Officers can see where change occurred and whether the follow-up was clear enough to judge it. |

## Bavan's imagery plan

Start with **BR051** as one complete case. Give Ithyaash and Pranav the simulated cases below while waiting for source imagery. Keep the RGB comparison working independently of model training.

| Deadline (IST) | Deliverable and acceptance check |
| --- | --- |
| Dec 26, 11 PM | Share the [case format](imagery/README.md) with Ithyaash and Pranav. Get the BR051, BR012 and BR021 image index from Pranav. Confirm map dimensions, threshold and missing-confidence behavior with Dwaragesh. |
| Midnight | Align BR051 A, B and C to the same CRS, transform and dimensions. Record acquisition dates, scene IDs and pixel scale. Verify alignment against a stable landmark. |
| Dec 27, 3 AM | Exclude cloud, shadow and missing pixels. Compute NDVI only with red and near-infrared bands. Otherwise label the RGB fallback. Compare coverage counts with Ithyaash and confirm the cloudy case stays unranked. |
| 6 AM | Deliver a transparent outline and change heatmap on the shared grid. Test the BR012 boundary and BR021 grove with Pranav. Keep missing confidence blank. |
| 8 AM | Freeze the five demo cases. Check the Xingu hold and Tumucumaque reference period. Verify every image URL, attribution and evidence version in the API and export. |
| 10 AM | Compare the hosted layers on a second device. Verify dates, visible area and mask alignment. Spend the remaining hours fixing demo failures before adding sites. |

## Run the imagery demo

Use Python 3.12 or newer. From the repository root in PowerShell run

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r imagery/requirements.txt
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m imagery.demo
```

On Linux or macOS use `.venv/bin/python` for the last three commands. Open `build/imagery/SIM-CLEAR/case.json` and `build/imagery/SIM-CLOUD/case.json`. Both simulate 90% persistence. Only the first meets the coverage threshold. Neither represents a Brazilian site.

## Pull requests and delivery

Use a feature branch and open a PR against `main`. [Demeter CI](.github/workflows/ci.yml) checks the PR diff, lints workflows, runs the imagery tests and builds both cases. Successful runs on `main` publish a seven-day simulated imagery artifact in GitHub Actions. This delivers test data only. The API and frontend still need build commands and hosting targets.

After the first successful run, a repository administrator can require **PR checks** before merging. See [AGENTS.md](AGENTS.md) for project context and handoff rules.

## How an officer will review a case

1. **Open one case.** Group nearby reports within a 14-day window using a 500 m neighbour radius. Keep each source ID and date. A lone alert gets its own case.
2. **Inspect three dates.** Compare the baseline **A** with the first observation of change **B** and the follow-up **C**. Toggle the original imagery, cloud mask, change outline, heatmap and nearby fire detections.
3. **Check the evidence.** Show cloud cover, usable coverage, persistence and model confidence separately. A missing follow-up or coverage below **70%** puts the case in **Needs clearer imagery**, outside the ranked queue.
4. **Decide and explain.** An officer can escalate, monitor, request another image or dismiss with a reason. The HTML or JSON handover will retain the evidence, reviewer, timestamp, notes and earlier decisions.

### How to read the numbers

In a simulated case, 100 pixels show an initial change. The follow-up reveals 90 of them and 81 still show change. **Coverage is 90/100** and **persistence is 81/90**. If clouds left only 60 visible, the case would wait for a clearer image even if all 60 still showed change.

The proposed **investigation priority** gives up to 30 points for change strength, 30 for persistence, 20 for visible area, 10 for repeat alert dates and 10 for overlap with a protected area. The officer can inspect each contribution and any missing inputs. Only a reviewer decides what happens next. Satellite evidence alone cannot establish illegal cutting.

## Evidence and limits

- **Imagery.** The Brazil sample covers 100 sites in July 2023, 2024 and 2025. These 300 observations have no field-verified loss labels. The sample contains modified [Copernicus Sentinel data](https://registry.opendata.aws/sentinel-2-l2a-cogs/) (2023–2025).
- **Alerts.** A separate sample has 845 candidate points derived from changes in the Sentinel-2 vegetation index (NDVI). Label these separately from [Global Forest Watch](https://data.globalforestwatch.org/datasets/gfw::integrated-deforestation-alerts/about) summaries and simulated reports. The points have no verified field outcomes.
- **Evaluation.** Use [Forest-Change](https://huggingface.co/datasets/JimmyBrocko/Forest-Change) only if its terms permit the intended use. Keep [JL1-CD-Trees](https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees) separate because its labels cover broader changes. Benchmark results cannot establish accuracy at the Brazilian sites.

The team used ChatGPT and Codex to help with research, planning, documentation, imagery fixtures, tests and CI setup.
