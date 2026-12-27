# Imagery handoff v1

For real three-date Sentinel-2 evidence, follow the [Phase 2 review guide](PHASE2.md).

Run the [demo commands](../README.md#run-the-imagery-demo) to generate two self-contained directories. Each contains case.json and eight PNGs. Resolve paths relative to that manifest. Serve the directory through the application when integrating. The 32 by 32 pixel diagrams use a simulated local grid and invented dates. Do not plot them as geographic observations.

| Field | Meaning |
| --- | --- |
| case_id, source, version | Stable fixture identifier, simulated provenance and evidence revision. |
| alert_date | Report date, separate from acquisition timestamps. |
| frames | A baseline, B first change observation, C follow-up. Each has acquired, grid, image and valid. Dates use YYYY-MM-DD. |
| grid | Size in width, height order. Transform uses Rasterio affine order a, b, c, d, e, f. The fixture scale is illustrative. |
| valid | Binary PNG. White means usable. Black means excluded. Do not infer validity from RGB colors. |
| overlays | Transparent A/B outline and red binary change layer. These are illustrative masks, not model probabilities. |
| hectares | Null for simulated or unreliable ground scale. |
| metrics | Fractions in [0, 1], integer pixel counts and a proposed imagery state. Null means unknown. |

## Example results

| Case | Valid A/B tile | Flagged | Visible at C | Persistent | Follow-up coverage | Persistence | State |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SIM-CLEAR | 100% | 100 | 90 | 81 | 90% | 90% | eligible |
| SIM-CLOUD | 100% | 100 | 60 | 54 | 60% | 90% | needs_clearer_imagery |

Count A/B change only where both images are valid. Intersect those pixels with C validity to obtain visible. Count A/C change only inside visible. Divide visible by flagged for follow-up coverage and persistent by visible for persistence. Retain the unrounded ratios for the 70% checks.

Missing C or unknown coverage blocks ranking. An empty initial mask on otherwise usable imagery goes to open_review without a persistence estimate. Only an officer can dismiss it.

## Moving to real scenes

Validate the actual raster headers before computing metrics. The helper checks supplied metadata and mask dimensions, and does not reproject rasters or detect clouds. Align imagery first, resample categorical masks with nearest-neighbor interpolation and exclude invalid pixels before calculating changes. Store original scene IDs, band choices, cloud-mask method, threshold, source license and processing version with the real handoff. Confirm the final field names with the API and UI owners.

For the five real walkthrough sites, see the [Sentinel-2 preprocessing and attribution guide](SENTINEL.md).
