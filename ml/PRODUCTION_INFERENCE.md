# Reproduce and check the original Siamese U-Net

## Inputs

Use a trusted copy of `siamese_p3t4.pt` from the training team. Put it in
`build/ml_benchmark/` outside the public tree. The [v1 record](forest_change_v1.json)
pins SHA-256 `c90aa0106438e8849ad02ed29a818007ff94f4daa3915a3678d7e377acb995a6`.
A mismatch blocks deserialization. Keep all weights, scenes, builds and review data out of Git.

For a full run, use `datasets/Sentinel-2/manifest.csv` and its 300 July RGB,
10 m and SCL scene sets, plus `datasets/brazil_hackathon/manifest.json` and
the Xingu and Tumucumaque rasters. Follow the [data setup](../README.md#local-dataset-setup-for-all-teammates)
and [imagery guide](../imagery/JULY.md). The two hotspots and three primary
BR sites require original rasters. For the other 97 sites, stage_brazil records
a digest for each binary validity mask. Re-stage old archives with the original
rasters if those digests are missing. A same-size mask with a shifted cloud
footprint can otherwise preserve the valid pixel count and distort the result.

## Local build

Use Python 3.11 and Node 22.12+ or 24. Run from the repository root.
Create an isolated environment with `python -m venv .venv` using Python 3.11.
Activate it with `.\.venv\Scripts\Activate.ps1` on PowerShell or
`source .venv/bin/activate` on macOS or Linux. Confirm `python --version`.
Install the inference requirements separately from the training environment.
The tested laptop ran Python 3.11.9 on Windows with PyTorch 2.6.0+cu124 and
torchvision 0.21.0+cu124 on CPU. CUDA is optional. Other platforms may have
different wheel availability, PNG encoding or floating point rounding.

```sh
python -m pip install -r ml/requirements-inference.txt -r backend/requirements.txt
python -m pip check
npm --prefix frontend ci
python -m scripts.stage_frontend_previews
python -m scripts.stage_brazil datasets/Sentinel-2
npm --prefix frontend run build
python -m scripts.audit_predictions --built --report build/site-replay.json
python -m scripts.serve_review
```

The staging commands regenerate the acquisition index and RGB counts. Inspect
any changes before committing. The build passes `--output frontend/dist/evidence`
to Python. It publishes an index only after all 102 sites succeed. With no
default weights the build serves RGB only. An explicitly configured missing
checkpoint fails the build. The server uses precomputed derivatives.

For a shared data disk, set `DEMETER_CHECKPOINT`, `DEMETER_DATASETS` and
`DEMETER_PYTHON` to absolute paths for the Node build. Pass the corresponding
paths explicitly to the Python commands. For example, after staging the previews
and compiling the frontend, the underlying inference command is

```sh
python -m scripts.predict_sites --checkpoint build/ml_benchmark/siamese_p3t4.pt --datasets datasets --output frontend/dist/evidence
```

Run the full build to update the HTML model marker as well. With the server
running, use a second activated terminal for `python -m scripts.check_catalogue`.
For browser checks install Playwright and Chromium as described in the README,
then run `python -m scripts.check_heatmaps`. It verifies both model area labels
against the published pixel counts and checks overlay alignment.

## Partial data and interpretation

To check only the real imagery on hand, stage individual cases, then run the
audit without `--built`. It uses temporary copies and never publishes a partial
index. Each report needs a fresh filename. Missing or invalid sites exit 1.
With `--built`, the complete model index is mandatory and the replay checks
the input, mask and heatmap digests as well as pixel counts on the same machine.

```sh
python -m scripts.stage_frontend_previews --site para_hotspot_xingu --site tumucumaque_pa
python -m scripts.audit_predictions --report build/partial.json
```

The local review matched **102 IDs and 306 dated acquisitions** to FastAPI
exports. Only two real sites had imagery available for prediction. The 100 BR
sites remain unverified at pixel level. No independent site labels were supplied.

| Site | A/B usable | A/B flagged | A/B ha | A/C usable | A/C flagged | A/C ha | Persistent ha |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Xingu | 262120 | 116323 | 1163.23 | 0 | Unknown | Unknown | Unknown |
| Tumucumaque | 258964 | 280 | 2.80 | 258792 | 669 | 6.69 | 1.76 |

Each eligible 10 m pixel contributes 100 m² or 0.01 ha. With no jointly
usable pixels the area is unknown. Xingu's large initial flag has no usable
follow-up. At Tumucumaque, 104 visible initial flags fell below threshold
later. The RGB comparison alone flagged 58 additional pixels at B and 403 at C.
Inspect these disagreements for potential misses, crop cycles, seasonal colour
shifts, registration errors and regrowth. A change in appearance cannot
identify cause. Use [blinded review](BLINDED_VALIDATION.md) and independent
labels to measure agricultural false positives before changing the decision rule.

## Accuracy and calibration

The **existing locked** Forest-Change comparison uses 53 held-out pairs in
three image groups. The first two rows are the saved calibrated benchmark
policies. The interactive RGB fallback uses a different, raw 0.5 cutoff.
Rendering changes leave v1 decisions unchanged. There is no new test-set gain.

| Policy | IoU | F1 | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB benchmark | 0.115753 | 0.207488 | 0.203405 | 0.211739 | 0.019382 |
| Original v1 | 0.164904 | 0.283121 | 0.345800 | 0.239677 | 0.010598 |
| v2 experiment | 0.160728 | 0.276943 | 0.492035 | 0.192703 | 0.004650 |

See the [v1 evidence check](../README.md#verify-the-forest-change-release)
and [v2 paired analysis](V2_BENCHMARK.md). V1 missed 212054 labelled pixels.
V2 avoided 70977 false positives but missed 13101 more pixels. Keep v1.

For the new **validation-only** comparison, use the pinned archive and run

```sh
python -m scripts.validate_v1_views datasets/Forest-Change/Forest-Change-dataset.zip build/ml_benchmark/siamese_p3t4.pt
```

| V1 on 49 validation pairs | IoU | F1 | Precision | Recall | FPR | Exact boundary F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.342340 | 0.510065 | 0.496905 | 0.523940 | 0.013245 | 0.100841 |
| Four views | 0.342582 | 0.510333 | 0.498773 | 0.522442 | 0.013109 | 0.099997 |

Four views average the original and three inverted flips before the frozen
Platt mapping and 0.17 threshold. Exact boundary F1 compares one-pixel inner
rims with eight neighbours and no spatial tolerance. The candidate lost
412 true positives and boundary F1 fell. Production keeps the original mask.
The heatmap gives each inner rim full opacity and dims subthreshold pixels.

On these same validation pairs, the original model's pixel Brier score fell
from 0.034904 raw to 0.016125 with the existing Platt mapping. These data
participated in calibration. This is a fit diagnostic only. Priority is the
flagged fraction of jointly usable pixels. Site confidence stays unavailable
(`confidence_available=false`).
