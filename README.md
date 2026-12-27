# Demeter - Forest Guard

[Local forest-loss research desk and reproducibility guide](FOREST_REVIEW.md) · [Brazil release tracker](https://github.com/ithyaash3090/Demeter-Forest-Guard/issues/166)

**Forest-cover alert triage** · HyperLearningTech Winter Hackathon ’26

## Project & Team Identity

| Field | Details |
| --- | --- |
| **Team Name** | **Team Texperts** |
| **Problem Statement ID** | **HLT-EI-13** |
| **Category** | **Environmental Innovation** |
| **Team Lead** | **Ithyaash S** |
| **Repository Roadmap** | [ROADMAP.md](ROADMAP.md) (7 Phases · 4 Tasks/Phase · 4 PRs/Phase per Member) |

**Which alerts warrant a field visit?** Demeter will help forest officers compare satellite images, see whether a change persists and record why they chose to investigate, wait or dismiss an alert.

At **BR051 in Brazil**, the share of pixels classified as vegetation fell from **95.3%** in July 2023 to **15.2%** in July 2025. The fields turned brown while the forest edge remained visible. The vegetation class includes crops and grass. An officer needs to see *where* the change occurred before sending a team.

The [build roadmap](ROADMAP.md) tracks the seven phases. See [Field and review tools](#field-and-review-tools) for six additional features and [implementation status](ROADMAP.md#additional-feature-deliveries) for their commits, source files and tests.

## Team Members, Lead & Roles

**Team Lead:** **Ithyaash S** leads **Team Texperts**, coordinating architecture, integration checkpoints, backend delivery and final submission sign-off.

| Team Member | GitHub | Role | Responsibilities | Why This Matters |
| --- | --- | --- | --- | --- |
| **Ithyaash S** | [@ithyaash3090](https://github.com/ithyaash3090) | **Team Lead & Backend** | Leads the team and integration checkpoints; owns alert grouping, scoring, FastAPI, SQLite and exports. | Officers can see why a case ranks highly and recover every earlier decision. |
| **Pranav Prasad K** | [@pranavprasad25](https://github.com/pranavprasad25) | **Product, Frontend & Demo** | Builds the React and Leaflet map, queues, image controls and report export. Leads the walkthrough. | Officers can check the original images, explain a decision and hand the case to a colleague. |
| **Dwaragesh K** | [@AnonymoushackDwrks](https://github.com/AnonymoushackDwrks) | **Machine Learning & Calibration** | Compares a Siamese U-Net with RGB difference and tests on held-out images. | Reviewers can see what the model misses and when a confidence percentage is justified. |
| **Bavan Vijaya Raja M K** | [@bavanvrmk](https://github.com/bavanvrmk) | **Geospatial Analysis & Imagery** | Owns the [three-date imagery handoff](#bavans-imagery-plan), valid-pixel masks, coverage checks and overlays. | Officers can see where change occurred and whether the follow-up was clear enough to judge it. |

## Execution Cadence & PR Workflow

Work is organized into **7 Phases** in [ROADMAP.md](ROADMAP.md), with **4 tasks per phase**:

- Every team member (**Ithyaash S**, **Pranav Prasad K**, **Dwaragesh K**, **Bavan Vijaya Raja M K**) creates **1 Pull Request (PR) for each task** in their area of ownership.
- **Per phase:** 4 tasks × 1 PR per member = **4 PRs per member** (**16 PRs per phase** across the team).
- **Across all 7 phases:** **28 PRs per member** (**112 PRs total**).
- **Required CI & Merge Gate ([ci-checks.yml](.github/workflows/ci-checks.yml) & [ci.yml](.github/workflows/ci.yml)):** Every PR to `main` runs **Budget Quality Check** and **CI Quality Check**, followed by **Merge to Main CI Check** (alongside **PR checks**). Only when all checks thoroughly pass can the PR be merged into `main`, and **any team member can merge into `main`** (0 required reviewer approvals).

## Run the frontend

See the [reviewer guide and timed walkthrough](REVIEW_GUIDE.md) for evidence checks, recovery steps and browser verification.

Use Node.js 20.19+ or 22.12+ and npm. From the repository root run

```sh
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite. The map and review queue open together. Select a pin or queue row to inspect imagery and record a decision. **All sites** returns to the overview without clearing your filters. A link such as `/?case=BR051` opens a case directly. With a verified model run, choose **View predicted change** for the comparison overlay. Expand **Source details** for scene IDs and simulated alert reports. The Leaflet basemap uses online OpenStreetMap tiles. If the queue service fails, a site menu offers access to the local image index without assigning ranks.

The [shared site index](frontend/src/sites.json) contains WGS84 centres and Sentinel-2 acquisition metadata. BR051, BR012 and BR021 use the July sample credited under [Evidence and limits](#evidence-and-limits). Xingu uses the cloudy follow-up from 8 December 2026. Tumucumaque uses the clear follow-up from 25 October 2026. Both include modified Copernicus Sentinel data (2025–2026) from [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a). The API supplies simulated alerts for review practice. The display groups indexed sites using the detector masks, without seeded priority points. They do not establish field outcomes.

From `frontend/`, run `npm run lint`, `npm run typecheck`, `npm test` and `npm run build` to reproduce the frontend checks. Use `npm run preview` to open the production build locally.

The original demo API retains the queue states `ranked`, `needs_clearer_imagery` and `open_review`. The case panel uses the report fields `case_id`, `version`, `source`, `source_id`, `alert_date` and `frames`. Each frame shows its `acquired` date and `stac_id`. Source details distinguish the simulated alert record from the Sentinel-2 imagery. Xingu and Tumucumaque have no independent alert date in these samples. The live service supplies simulated alert dates for these two sites.

Server handovers include a separate `benchmark` section from the [Phase 3 held-out results](backend/forest_change_benchmark.json). It compares RGB difference and Siamese U-Net on 53 Forest-Change test pairs. Both HTML renderers show the five pixel metrics and validation-selected thresholds. JSON also records model provenance and the checkpoint digest. These results cannot establish accuracy in Brazil or calibrate an individual alert. The benchmark thresholds apply to Platt-calibrated outputs and do not change the raw RGB preview threshold.

Open **Simulated review and exports**, then choose **Preview report** under Decision history. Switch between HTML and JSON to inspect and download the same saved snapshot. Reopen the preview to refresh it. The UI requests `GET /api/cases/{id}/export` and checks the case, source, evidence revision and saved decisions against the review. Only HTTP 501 enables a clearly labelled browser snapshot from a fresh case GET. An unavailable or inconsistent history blocks download. Draft form entries stay out of both files.

### Reproduce the trained predictions

The viewer separates the saved Siamese U-Net benchmark, dated Sentinel-2 RGB differences and practice reviews. The benchmark derives pixel accuracy, precision, recall and F1 from the frozen held-out confusion counts. A missing prediction leaves the site open for review.

The only accepted weights are the original P3-T4 Siamese U-Net with shared ResNet-34 encoder. [The release record](ml/forest_change_v1.json) pins the SHA-256 digest, validation-only Platt parameters and calibrated cutoff of 0.17. The weights stayed on the training machine. A different checkpoint, including a retrained model, fails verification before deserialization.

Use a clean Python 3.11 environment and the [inference setup and audit guide](ml/PRODUCTION_INFERENCE.md). Stage the 102 sites first. With a trusted copy of the original file in the ignored location, run these commands from the repository root.

```sh
python -m pip install -r ml/requirements-inference.txt -r backend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m scripts.audit_predictions --built --report build/site-replay.json
```

The scorer follows the CPU benchmark input layout and scaling. Each image pair uses A as its baseline. Only pixels usable on both dates contribute. The 97 extra sites require binary validity files from `scripts.stage_brazil`. The five primary sites are checked against their original RGB and SCL rasters. These sites have no verified local accuracy or case confidence.

The production build runs CPU inference on both date pairs for every site when `build/ml_benchmark/siamese_p3t4.pt` exists. Set `DEMETER_PYTHON` to the Python executable with the imagery and PyTorch dependencies if needed. A mismatched checkpoint stops the build. Without the file, the build excludes old prediction files and publishes the RGB measurements and saved benchmark. Vercel staging verifies the source and overlay checksums and recounts model flags. It never uploads weights.

When verified masks are available, the three display groups use the original flags. Below 70% usable A/B coverage or 70% visibility of those flags at C, the site needs clearer imagery. Otherwise a nonempty mask gives **Change flagged**, and an empty mask leaves **Open review**. Neither case is automatically dismissed. Within the ranked group, sort descending by the higher of the A → B and A → C model priorities. Each priority is the number of predicted change pixels divided by the pixels usable on both dates of that pair, shown as a percentage. The network produces per-pixel scores. The review interface derives the priority from its thresholded masks. It does not measure confidence or verified loss. Equal shares keep the site order. No usable pixels means no score.

The three images select the original acquisition. **Show heatmap** and **Hide heatmap** control the overlay for each comparison. A verified run uses the calibrated per-pixel scores and its locked threshold. In the absence of a verified run the interface labels the queue as a demo, shows the RGB heatmaps and leaves both model priorities unavailable. The saved test metrics stay on the overview. Expand **Add a decision** to append to the investigation history. The HTML and JSON handovers retain the original practice records.

### Explore all 102 sites

The map combines BR001–BR100 with Xingu and Tumucumaque. Select a numbered marker to zoom into nearby sites. A number counts sites in the current view. It has no effect on the source reports or the ranking. Use **Find a case** to jump to an ID. Each case has three dated observations, a decision history and HTML and JSON handovers.

In the separate demo API, the original five scenarios retain their simulated reviews and metrics. The other 97 use measured RGB change counts from the July 2023, 2024 and 2025 Sentinel-2 previews. Their simulated report dates are one day after B. A zero initial mask leaves a case open. A positive mask with sufficient visibility can be ranked. These observations have no field labels or calibrated probability of forest loss. Protected-area and fire context are unavailable for these extra tiles.

For the full build, first stage the five primary cases as below. Then use the complete Sentinel-2 archive with all 300 RGB, 10 m and SCL files. From the repository root run

```sh
python -m scripts.stage_brazil /path/to/full/datasets/Sentinel-2
npm --prefix frontend run build
python -m scripts.serve_review
```

In another terminal run `python -m scripts.check_catalogue` to match all 102 JSON exports with 306 dated images and decode their overlays. The archive command regenerates [acquisition metadata](frontend/src/additional.json) and [raw counts](backend/rgb_counts.json). Keep the scenes and rendered assets outside Git. The five-site walkthrough remains a focused subset of the full catalogue.

### Compare three dates locally

Install the Python requirements from the repository root and prepare the [local datasets](#local-dataset-setup-for-all-teammates). The installer supplies Xingu and Tumucumaque. For BR051, BR012 and BR021, use the [July downloader](imagery/JULY.md) or an existing Sentinel-2 sample with its manifest, previews and classification files under `datasets/Sentinel-2`. Run the following commands from the root before starting Vite in a second terminal.

```sh
python -m pip install -r imagery/requirements.txt -r backend/requirements.txt
python -m scripts.stage_frontend_previews
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Use `--site BR051` to stage just one site or `--rgb-only` for the preview images alone. Vite serves the ignored `frontend/public/evidence/` directory and proxies `/api` to FastAPI on port 8000. Stage before building a local demo. Vite copies public files into the build, so check data permissions before sharing it.

In RGB mode, use **A → B · Show heatmap** or **A → C · Show heatmap** to open a comparison directly. The measured area counts all jointly usable pixels meeting the raw RGB threshold on that pair. At 10 m resolution each verified UTM pixel contributes 0.01 ha. The C total includes changes first seen at C. Persistence counts only the original B flags still visible and flagged at C. No joint coverage means the area is unknown. Colour change alone cannot establish forest loss.

For a previously staged full catalogue with its original primary rasters and archived validity masks, run `python -m scripts.measure_catalogue` before rebuilding to refresh all comparisons. With the built review server running at port 8000, `python -m scripts.check_heatmaps` independently recounts the source pixels and checks the displayed areas and alignment for every pair.

Select a date with the arrow keys. Open **Sentinel-2 image quality** to inspect the usable pixel share, cloud cover and usable image footprint for that date. The Sentinel-2 scene classification supplies these measurements. A fully usable 256 × 256 tile at 10 m resolution covers 655.36 ha, regardless of how many pixels changed. With verified inference, the predicted area for each pair uses the number of usable pixels flagged by the Siamese U-Net multiplied by the verified pixel area. Without a verified run, the case shows a separate RGB measurement and leaves model priority and predicted area unavailable.

The cloud mask follows the [imagery classification policy](imagery/previews.py). Without model weights, the heatmap and outline use the [raw RGB difference baseline](ml/rgb_diff.py) against A, excluding unusable pixels on either date. The outline uses the detector’s default 0.5 threshold. The optional local fire layer stays outside the case viewer. It is staged for C only when the existing [Global Forest Watch VIIRS sample](https://data.globalforestwatch.org/) for Pará in Q4 2026 includes points inside the tile from B through C. Missing detections in this limited sample cannot establish an absence of fire. Keep the underlying source terms and attribution with the imagery and fire data.

### Trace a change through all three dates

Stage the previews with overlays enabled, then select **C · Follow-up**. Expand **RGB baseline comparison**. The three-date RGB comparison follows only pixels flagged at B against A. Toggle the layers to locate pixels that still meet the threshold, those now below it and those that cannot be assessed at C. Changes first seen at C appear in the ordinary heatmap only.

Coverage divides visible flags by all original flags. Persistence divides flags still above threshold by visible flags. If none are visible, persistence is unavailable. Below 70% usable A/B coverage or 70% visibility of the original flags, wait for clearer imagery. An empty initial mask with sufficient A/B coverage leaves the case open. For the original five scenarios these preview measurements remain separate from the simulated API scores. For the 97 additional sites the API verifies the raw counts and uses them in triage.

### Five-case browser check

After installing the backend requirements and building the frontend, run these optional checks from the repo root in your virtual environment. Playwright is only needed for this walkthrough.

```powershell
python -m pip install playwright
python -m playwright install chromium
python -m scripts.check_review
```

The check serves the production build and FastAPI together on a temporary loopback port. It uses a new SQLite database and blocks external map tiles. It checks queue placement, source alerts, acquisition metadata, priority and report identity across BR051, BR012, Xingu, BR021 (FG-02) and Tumucumaque. The check then saves two simulated reviews on BR021, reloads the page and compares the timeline with both API receipts and the original evidence. Only the site identifier is kept in the URL. On a phone-sized viewport, the walkthrough downloads both files and checks the case and decision IDs, action, reviewer, reason, notes, timestamp and evidence version against the screen. It also checks the FastAPI HTML response and runs `python -m backend.exports` against the disposable database, reading both CLI files back before cleanup. A mismatch between supplied API frames and the site index pauses review and export.

For keyboard review, press **Tab** to reach search. Type a site ID and press **Enter** when a single case matches. Press **Tab** to reach the acquisition dates. Use arrow keys on dates and **Space** on layers. Use **Enter** to expand **Simulated review and exports**, then **Tab** through the review. After saving, continue to **Preview report**. **Escape** closes it and returns focus. The walkthrough checks this path at 320 pixels with forced colours and reduced motion enabled.

For a visual asset check, stage the previews **before** building and run `python -m scripts.check_review --require-images`. This checks decoded RGB images and aligned overlays at all 15 dates, including the clouded Xingu follow-up where change layers must be unavailable.

### Production demo and walkthrough

Run `python -m scripts.serve_review` from the repository root after the frontend build. This serves the compiled app and FastAPI together at `http://127.0.0.1:8000`. Stop any existing service on that port first or choose `--port 8010`. The default SQLite file is `build/review-demo.sqlite3`. Pass `--db` or set `DEMETER_DB_PATH` to a persistent file outside the frontend build. Reuse that path on restart.

For a team host, mount persistent storage and put access control in front of the demo. The API accepts reviewer input without authenticating users. Use only approved preview files and simulated decisions. The server accepts `PORT` and an explicit `--host` bind address. A local check does not establish that the hosted service or its storage is working.

With the five-site previews staged before the build and Chromium installed, run `python -m scripts.record_walkthrough --rehearse`. Then run `python -m scripts.record_walkthrough` to record a silent, captioned, five-minute WebM in a new `build/walkthrough-YYYYMMDD-HHMMSS/` directory. The recorder saves both BR021 downloads alongside the video after validating the JSON against SQLite and comparing the two HTML history entries to the API. Rehearsal mode discards the samples. Both commands start an isolated server, use a fresh browser session and write only to a temporary review database. The recording follows the [five-minute demo](ROADMAP.md#five-minute-demo) and uses the benchmark bundled with the API export. The historical Tumucumaque statement is limited to the local Hansen Global Forest Change loss-year tile through 2024. Keep recordings outside Git.

### Vercel team demo

The production index stores the deployment time, environment and Git revision in the `demeter-deployment` meta tag. Build the frontend from a clean checkout of the revision being published before running `python -m scripts.stage_vercel build/new-release`. The staged Vercel build stamps the page once, so reloads and API restarts preserve the same time.

Open the [team sign-in](https://demeter-forest-guard.vercel.app/api/login) with the shared demo key. The secure, HTTP-only session expires after 12 hours. Reviewer names are self-reported. Use simulated reviews only. Static preview images are public. The same-origin FastAPI routes require sign-in for case data, decisions and exports. The hosted API excludes ingestion.

Each request reads the private `review.sqlite3` snapshot from Vercel Blob into a temporary directory. A save returns 201 only after a conditional upload succeeds. A concurrent change returns 409. Reload before retrying. If storage is unavailable, check history after recovery before resubmitting. This whole-file approach is intended for demo traffic. Each write transfers the complete SQLite file.

1. On a new Vercel project, connect a private Blob store to Production and set a random `DEMETER_TEAM_KEY` as a sensitive variable. Keep keys and session files outside the repository.
2. Only for an empty store, supply its `BLOB_READ_WRITE_TOKEN` in a trusted local environment and run `python -m backend.review_store`. This creates and verifies a fresh SQLite snapshot with overwrite disabled. Remove the token from the local environment afterwards.
   For an existing five-case store, run `python -m backend.review_store --expand /private/path/before-expansion.sqlite3` with the store token available. Use a new backup path outside the checkout. The migration checks SQLite integrity and decision history before its conditional write. A concurrent save requires a fresh attempt.
3. Stage the [full archive](#explore-all-102-sites) and the approved previews. [Generate the trained predictions](#reproduce-the-trained-predictions) before building the frontend. From the repository root, run `python -m scripts.stage_vercel build/vercel-release` with an empty destination. The staging script includes the API, compiled UI and indexed Sentinel-2 derivatives. It omits fire detections, raw scenes, credentials and local databases.
4. Link the staging directory with `vercel link --cwd build/vercel-release` and run `vercel deploy --cwd build/vercel-release --prod`. Use a fresh staging directory on subsequent releases. Deploying only `frontend/` would omit the API.

To check the full RGB-only release, use a matching local build with all 102 sites staged and Playwright Chromium installed. Choose a new CSV path and set `DEPLOYED_REVISION` to the 12-character commit deployed to production.

```sh
python -m scripts.check_release_ui --team-key-file /private/path/team-login.txt --revision "$DEPLOYED_REVISION" --coverage-csv build/site-coverage.csv
```

The optional coverage check opens each case, compares the three image dates and quality values with the local previews, toggles each available heatmap and checks its alignment. It verifies that history and both download controls are available. It saves one row per date after the whole run passes. A clear comparison with zero flags shows 0.00 ha. Missing joint coverage shows Unknown. The model column stays unavailable. Omit `--coverage-csv` for a release with trained predictions.

Run `python -m scripts.check_catalogue --team-key-file /private/path/team-login.txt` for all deployed cases. Check the five walkthrough cases, image layers and report previews in a clean phone-sized Chromium context with an authenticated Playwright session.

```sh
python -m scripts.check_review --url https://demeter-forest-guard.vercel.app --storage-state /path/to/session.json
```

Use the [five-site device check](imagery/DEVICE_CHECK.md) for per-layer screenshots, file comparisons and an independent physical-device review.

For a host behind sign-in, pass `--storage-state` with a local Playwright session-state file. Keep that file outside the checkout. The hosted check uses same-origin read requests, so it can run against an existing review history. For hosted sign-off, also repeat the keyboard, save, reload and export checks on a dedicated demo database. Restart the host and verify that both saved decisions are still there.

## Field and review tools

Dwaragesh K implemented these six tools. The four browser tools below describe their original feature branches. They are excluded from the deployed map and review queue. The two command-line tools remain available.

| Tool | Where to find it | What to do |
| --- | --- | --- |
| Forest monitoring analytics | [Analytics branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/dwaragesh/forest-monitoring-analytics) · **Monitoring analytics** | Refresh the case list, select a queue or decision bar to filter sites, then open a site. The CSV contains the full snapshot. Persistence ranks only sites in the ranked queue with a known rate. |
| Field visit planner | [Planner branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/field-visit-planner) · **Plan field visits** | Replace the sample start and stops. Compare distances for the original and suggested routes, then print or export GPX waypoints. Distances are one-way straight-line estimates. Check road access separately. |
| Offline field evidence | [Field tools branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/dwaragesh/field-evidence-followup-privacy) · **Field inspection · offline kit** | Download the site form before leaving coverage. Record a finding, notes, an optional photo and GPS fix. Export the inspection JSON from the same browser. It stays on the device and does not update the case. |
| Follow-up reminders | [Field tools branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/dwaragesh/field-evidence-followup-privacy) · **Follow-up reminders** | The latest decision suggests a review after three days for imagery requests or seven for monitoring. Snooze or change the date locally. Import the calendar file for reminders away from the app. Replace calendar events after rescheduling. |

### Work with downloaded handovers

Run each command from the repository root. Use original JSON handovers from **Preview report**. Neither command changes the source files.

**Privacy-reduced reports** · [Field tools branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/dwaragesh/field-evidence-followup-privacy/privacy). Choose a new output directory. UTF-8 mode also works on Windows consoles that cannot print the tool's arrows.

```sh
python -X utf8 -m privacy.report handover.json build/public-copy
```

Inspect `summary.html` and `summary.json` before sharing. The default profile removes coordinates, names, identifiers, notes and reasons. The optional `--profile regional` includes coordinates rounded to one decimal place. A distinctive location or sequence of decisions can still identify a case.

**Case handover comparison** · [Comparison branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/dwaragesh/handover-comparison). Supply two exports of the same case, oldest first.

```sh
python -m scripts.compare_handovers earlier.json later.json --json
```

The comparison lists changed evidence fields and added, removed or edited decisions. Exit code 1 means the earlier history was edited, reordered, removed or displaced. Appending decisions alone is allowed. To verify against the stored record, use the [handover verifier](#check-a-downloaded-handover).

## Local Dataset Setup (For All Teammates)

Raw datasets live locally under `datasets/` and are excluded from Git via [.gitignore](.gitignore) (`datasets/`, `*.tif`, `*.zip`, `*.pth`, `*.pt`, `*.db`, `.venv/`, etc.) so the repository stays lean and passes the **Budget Quality Check**.

Each teammate can install the exact same datasets locally from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-datasets.txt
python scripts/setup_datasets.py --all
```

To verify your local `datasets/` bundle (`datasets/brazil_hackathon/` ~42.7 MB + `datasets/Forest-Change/Forest-Change-dataset.zip` ~22.5 MB):

```powershell
python scripts/setup_datasets.py --verify
```

## Check a downloaded handover

From the repository root, with the backend and imagery dependencies installed, run the following commands. Replace the sample paths with your JSON downloads and demo database.

```sh
python -m scripts.audit_ml_release
python -m scripts.verify_handover build/exports/BR021-handover.json
python -m scripts.verify_handover --db build/review-demo.sqlite3 build/exports/BR021-handover.json build/exports/BR051-handover.json
```

The release audit checks shared package pins including imagery requirements, recomputes held-out metrics from the frozen confusion counts and compares them with the API benchmark and README. If the original evaluation JSON is present under `build/ml_benchmark`, the audit checks its digest and provenance too.

The handover checker accepts server JSON downloaded in the browser or written by `backend.exports`. It checks both copies of the decision history, evidence versions, grid alignment, visible and persistent pixel counts, queue eligibility, confidence fields and the published benchmark. A browser-only fallback without benchmark evidence cannot pass this check. No weights, satellite files or network access are required.

Each file gets a SHA-256 digest and a list of failures in the JSON output. Exit code 1 means a check failed. For example, `benchmark.siamese_unet_resnet34.recall` indicates a changed test result. With `--db`, the tool also compares the case to a read-only SQLite snapshot. A newer review can cause `database.case.decisions` on an otherwise consistent older export. Reopen the case and export again to check the latest revision.

Use a trusted checkout and database. Internal consistency alone cannot establish who produced a file, whether decisions were removed from both copies, or whether a field observation was correct. The checker does not authenticate a signature or assess forest loss.

## Verify the Forest-Change release

The [v1 release record](ml/forest_change_v1.json) pins the Siamese U-Net checkpoint digest, dataset revision, validation-fitted Platt parameters, thresholds and test counts. Both detectors used the same 53 held-out pairs. The U-Net missed about 76% of labeled change pixels. These results cannot establish accuracy at Brazilian sites or rule out change in an empty mask.

| Detector | Calibrated threshold | IoU | Precision | Recall | F1 | False positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB difference | 0.16 | 0.115753 | 0.203405 | 0.211739 | 0.207488 | 0.019382 |
| Siamese U-Net | 0.17 | 0.164904 | 0.345800 | 0.239677 | 0.283121 | 0.010598 |

The [v2 experiment](ml/V2_BENCHMARK.md) improved precision but missed more
small changes and reduced held-out F1 to 0.276943. The table above and saved
handovers retain the frozen v1 benchmark.

Use the original P3-T4 weights and evaluation JSON, the [P4-T2 CPU profile](https://github.com/ithyaash3090/Demeter-Forest-Guard/pull/59) for both models, and the [pinned Forest-Change archive](ml/DATASET_PERMISSIONS.md). The archive and weights stay local. Preserve the original evaluation bytes, including line endings. Retraining or reformatting the JSON can change a digest.

```sh
python -m ml.release --checkpoint build/ml_benchmark/siamese_p3t4.pt --evaluation build/ml_benchmark/forest_change_p3t4.json --cpu build/ml_benchmark/cpu.json --out build/forest-change-v1
```

The command verifies saved evidence without running inference or fitting new thresholds. It rebuilds the 25 linked groups, checks for image leakage, recomputes metrics from confusion counts, and checks CPU pair IDs, mask totals and timings. The CPU run recorded 12 more true positives and 47 more false positives for U-Net than the original evaluation. The cause is unresolved. The validator preserves these differences separately and blocks any other aggregate count changes.

Omit `--out` for a read-only check. A successful check with `--out` creates `release.json`, `release.md` and `errors.html` together in a new directory. A mismatch exits nonzero and leaves earlier reports intact. Latency varies by machine. Add `--max-p95-ms` with a positive limit to enforce a score-map timing budget on both models. Otherwise the report shows changes from the recorded p95 for review. Keep v1 unchanged when reviewing a new model or a new evaluation.

Open `errors.html` offline to inspect the verified CPU replay. Filter by linked group, lower U-Net F1 or zero overlap, then select a pair ID to compare the two detectors. Pair IDs retain their archive prefixes even when the group-isolated loader assigns them to test. No images or weights are embedded.

The report pools confusion counts before computing rates. **Gap without group** removes the entire named group, then subtracts RGB F1 from U-Net F1 on all remaining pairs. This shows how the result depends on which groups were sampled. A dash means a denominator or comparison is unavailable. The CPU results live under `cpu.error_review` in the JSON, separate from the frozen test metrics. See the [CPU error analysis](ml/CPU_BENCHMARK.md) for the recorded run.

Run `python -m unittest discover -s tests -p test_ml_release.py -v` to exercise the release checks with synthetic inputs and no downloaded weights.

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

Use a feature branch and open a PR against `main`. [Demeter PR & Main CI Checks](.github/workflows/ci-checks.yml) enforces **Budget Quality Check**, **CI Quality Check**, and **Merge to Main CI Check**, while [Demeter CI](.github/workflows/ci.yml) checks the PR diff, lints workflows, runs the imagery tests and builds both simulated cases. Successful runs on `main` publish a seven-day simulated imagery artifact in GitHub Actions. The frontend checks run in **CI Quality Check**. The [team deployment](#vercel-team-demo) uses a separate sign-in and persistent review store.

After the first successful run, a repository administrator can require **Budget Quality Check**, **CI Quality Check**, **Merge to Main CI Check**, and **PR checks** before merging, with 0 required reviewer approvals so any teammate can merge to `main`. See [AGENTS.md](AGENTS.md) for project context and handoff rules.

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
- **Evaluation.** Use [Forest-Change](https://huggingface.co/datasets/JimmyBrocko/Forest-Change) only if its terms permit the intended use. Keep [JL1-CD-Trees](https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees) separate because its labels cover broader changes. Benchmark results cannot establish accuracy at the Brazilian sites. See [ml/MODEL_CARD.md](ml/MODEL_CARD.md), [ml/DATASET_PERMISSIONS.md](ml/DATASET_PERMISSIONS.md), and [ml/CPU_BENCHMARK.md](ml/CPU_BENCHMARK.md) for model specs, CPU runtime metrics, and license boundaries.

The team used ChatGPT and Codex to help with research, planning, documentation, frontend development and tests.

## Field visit planner on the original feature branch

The following instructions apply to the [planner branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/field-visit-planner). Clear the five example sites and enter the officer's starting latitude and longitude in decimal degrees. Select indexed sites in the intended original order. The Escalated filter uses the latest decision from the queue snapshot when the tab opens. Reload to refresh decisions. Reloading resets the plan. The five example sites and office coordinates illustrate planning and do not imply actual escalations.

The planner calculates one-way Haversine distances in kilometres. It improves both a nearest-neighbour path and the selected order with open-path 2-opt, keeping the best result including the original. These estimates exclude roads, access constraints and the return trip. The route is a heuristic and may not be globally shortest. Leaflet requests OpenStreetMap tiles for the displayed area. Planning, GPX generation and printing run locally and work without tiles.

Switch map views to compare paths. Print and GPX always use the optimized order, starting at Forest Office. The GPX 1.1 file contains standalone waypoints and an ordered route. Run the planner tests from frontend/ with `npm test -- visits.test.ts VisitPlanner.test.tsx`.
