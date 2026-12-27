# What the Tumucumaque reference can tell a reviewer

Keep this case open. The 2024 reference ends before every image under review. It cannot validate or dismiss the later RGB signal.

Run `python -m imagery.tumucumaque` from the repository root after [dataset setup](../README.md#local-dataset-setup-for-all-teammates). Redirect stdout to a local JSON file to retain the acquisition IDs, input hashes, affine grid and counts. The command reads the installer GeoTIFFs directly. It checks the site centre and grid, matches the index to the installer and compares the historical counts with the installer summary. It uses a separate NumPy calculation of the RGB threshold without loading frontend decisions or predictions.

| Evidence | Observation | Interpretation |
| --- | --- | --- |
| Tree cover in 2000 | Mean 99.33% | Historical canopy estimate. It cannot describe canopy in 2026. |
| Loss year, 2001–2024 | All 262,144 local cells have code 0 | No loss recorded in this chip through 2024. The installer did not preserve a separate source coverage mask. |
| A, 18 August 2025 | 230 days after cutoff | Even the baseline is outside the historical period. |
| B, 20 October 2026 | 258,964 usable A/B cells and 58 RGB flags | A and B are 428 days apart. Check season, shadows and registration. |
| C, 25 October 2026 | 58 flags visible, 46 still above threshold | Five days of follow-up cannot establish lasting clearance. |

A visibility mask accepts SCL 4–7. The threshold is 0.5 of the maximum RGB Euclidean distance. A ratio of 46/58 describes the visible flags only. There is no independent 2026 ground truth here. Check later clear observations and dated external evidence before escalation. Do not infer legal status from the site name.

The installer sampled tile 10N_060W onto the Sentinel grid using nearest neighbour. Several 10 m samples can represent one original Landsat cell. Avoid treating them as independent historical events or assigning a precise area of loss. A changed hash requires checking the source version and running the audit again.

Contains modified Copernicus Sentinel data 2025, 2026. Historical layers adapted from Hansen et al. (2013), [Global Forest Change v1.12](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/download.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include cropping, reprojection and aggregation.
