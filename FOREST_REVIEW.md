# Forest conversion research desk

[Work tracker](https://github.com/ithyaash3090/Demeter-Forest-Guard/issues/166) · [Implementation plan](FOREST_PLAN.md)

This opt-in local desk has its own API, review ledger and model. It leaves the v1 checkpoint gate intact. Use it for research review on a trusted machine. It provides no multi-user authentication. Never infer legality from an alert.

## Reproduce

Use the repository's 102-site RGB staging steps and keep the primary July and Brazil GeoTIFFs in datasets. Use a separate CPU environment with ml/requirements-cpu.txt, requests and rasterio 1.5.2 for training. Use the imagery and backend requirements plus Playwright and Chromium for serving and checks. Run frontend npm ci, lint, typecheck, test and build.

```sh
python -m imagery.forest_sources reference
python -m imagery.forest_sources spectral
python -m imagery.forest_history datasets
python -m imagery.forest_context datasets fire
python -m imagery.forest_modis datasets
python -m imagery.forest_context datasets BR065 para_hotspot_xingu BR051
python -m imagery.forest_radar datasets
python -m scripts.gfw_key
python -m imagery.gfw_alerts datasets
python -m imagery.forest_stack datasets
python -m ml.brazil_loss datasets build/brazil-loss
python -m scripts.forest_bundle datasets build/brazil-loss build/forest-review frontend/public/evidence
python -m scripts.forest_audit build/forest-review datasets
python -m unittest discover -s tests -p "test_forest_*.py" -v
python -m scripts.check_forest --audit build/forest-review frontend/public/evidence
python -m scripts.serve_forest
```

Use [local review](http://127.0.0.1:8020/) and run `python -m scripts.check_forest` in a second terminal. Skip key setup when GFW_API_KEY is already available or the local configuration exists. The private key stays in the user profile. The API uses the localhost origin. Use fresh output directories when refreshing. Preserve earlier bundles and the SQLite database. Existing reference files are cached. Delete no prior evidence when obtaining a new snapshot.

## Data and use

- [INPE TerraBrasilis](https://terrabrasilis.dpi.inpe.br/) Legal Amazon PRODES annual mapping through 2025, previous clearing through 2007, non-forest, hydrography, conservation units, Indigenous areas and DETER view dates. Public WFS queries retain their URLs and retrieval times. Credit INPE in all derived work. Use historical boundaries as context, without claiming current legal status.
- Modified Copernicus Sentinel-2 L2A, Earth Search COGs, July 2023–2025 and two 2025–2026 sites. B04, B08, B12 and SCL registered to the 10 m grid. SWIR resampling does not increase native detail. [Sentinel-1 RTC](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc) via Microsoft Planetary Computer, three selected sites, same orbit within 24 days per acquisition. Display A to C VV/VH decreases as context only. Terrain effects and speckle are unresolved. Preserve Copernicus attribution.
- Hansen et al., University of Maryland, [Global Forest Change v1.12](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/download.html), canopy in 2000 and annual loss through 2024. Retain dataset attribution and CC BY 4.0 terms. Only prior-year losses enter the baseline.
- [GFW Data API](https://data-api.globalforestwatch.org/docs), UMD GLAD Landsat v20261226, WUR RADD v20261213 and NASA VIIRS fire events. Use under the provider and dataset-specific terms for local research. Redistribution has not been cleared. The review snapshot uses dates between A and C inclusive. Date-confidence pixels encode class and days from 2014-12-31. Reprojection uses nearest neighbours. Counts on the review grid are not numbers of independent alerts. Missing observations are unknown. Keep raw downloads and derivatives out of Git.

- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/download/) Terra and Aqua MODIS Brazil annual active fire records, 2023–2025. Credit NASA EOSDIS FIRMS. Keep annual URLs, observation dates and SHA-256 digests in reports. Use for contextual review under NASA Earth science data terms. Point locations are approximate and may include non-vegetation sources. The 2026 country file was unavailable on 2026-12-27.
- The terrain screen uses modified [Copernicus GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) surface elevations, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, supplied by the EU and ESA. Keep derivatives local. Include the [required modified-product notice](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf) before distribution.

## Local issue evidence · 2026-12-27

- [#151](https://github.com/ithyaash3090/Demeter-Forest-Guard/issues/151) · [Stack checks](imagery/forest_stack.py) and [verified export](scripts/forest_audit.py). All 306 observations have red, NIR, SWIR2 and SCL. July index IDs and Earth Search IDs follow different naming conventions. Check platform, tile, level and UTC date with the catalogue matcher, then verify each tile's exact source ID, asset URL, grid and offset flag. Each indices.tif contains NDVI and NBR pairs in A/B/C order, three valid masks and joint validity. Invalid index pixels are NaN. The audit CSV records actual source IDs, dates, usable pixel counts and digests. Xingu C has no usable optical pixels.
- [#152](https://github.com/ithyaash3090/Demeter-Forest-Guard/issues/152) · [History](imagery/forest_history.py) and [reference accounting](scripts/forest_audit.py). Ten July regions, ten chips per region. BR051 has 4,640 baseline forest pixels and no qualifying 2024 reference pixels. A missing annual reference cannot establish stability. Two later sites have no comparable labels.
- [#153](https://github.com/ithyaash3090/Demeter-Forest-Guard/issues/153) · [MODIS](imagery/forest_modis.py), [VIIRS](imagery/forest_context.py) and [boundary clipping](scripts/forest_bundle.py). Count reported point centres inside each chip and inclusive A–C dates. The snapshot contains 358 MODIS and 1,540 VIIRS records summed across sites. These counts may overlap. Xingu has nine MODIS detections in the available portion, Tumucumaque has unknown coverage and both lack 2026 MODIS data. Conservation units intersect 24 sites, Indigenous lands 16. Clip the two categories separately using pixel centres. BR051 intersects 5,981 conservation pixels and zero Indigenous pixels.
- [#154](https://github.com/ithyaash3090/Demeter-Forest-Guard/issues/154) · [Radar checks](imagery/forest_radar.py). Xingu, BR051 and BR065 use three distinct right-looking IW scenes each with fixed orbit number and direction. Require positive finite VV and VH at all dates. The 25° slope cutoff is a screening assumption. Exclude missing terrain and steep areas. This proxy cannot resolve radar layover or shadow. The 30 m surface model is resampled to 10 m for alignment. Xingu retains 261,661 comparable pixels and its optical hold. Unavailable triplets leave the RGB viewer usable.
- [Optical](tests/test_forest_sources.py), [baseline](tests/test_forest_baseline.py), [context](tests/test_forest_context.py) and [audit tests](tests/test_forest_screen.py) cover optical invalidity, dated point clipping, missing years, polygon overlap, terrain risk, no-data, unavailable channels and mismatched orbits. [Browser and ledger checks](scripts/check_forest.py) exercise the served desk and a disposable review database.

## Validation and limitations

The target is 2024 PRODES mapped clearing observed between A and C. It is an annual proxy for forest loss. It cannot prove permanence. Baseline eligibility requires at least 30% historical canopy, SCL vegetation, NDVI of at least 0.55 and no known prior clearance, non-forest or water exclusion. Only valid red, NIR and SWIR2 pixels in SCL classes 4–6 contribute. A 70% joint-visibility gate withholds site estimates. Very small denominators remain unreliable.

Six Sentinel regions train the boosted trees, two select a threshold and two evaluate it. July test groups are 21MXN and 20LRR. The latter has no positive reference pixels in sample. Reviewers should expect substantial geographic uncertainty. No external alerts or 2024 target polygons enter the feature vector. Mapped pixels of other ambiguous years are excluded from fitting and measurement of performance. Unmapped backgrounds are imperfect negatives. The data are retrospective. No field labels or calibrated local probabilities are available.

The first run on 814,781 eligible test pixels had 1,413 true positives, 960 false positives and 4,324 missed mapped pixels. Precision was 59.54%, recall 24.63%, F1 34.85% and IoU 21.10%. The same-support persistent NDVI rule had F1 16.00%. These figures exclude areas lost at the eligibility gate. Do not apply them to all Brazil or compare them directly with the unrelated Forest-Change benchmark. Independent review (#158) is optional. Track calibration separately in #159.

The dated snapshots require manual refresh. Scheduled feeds, production access controls, validated radar inference and hosted sign-off remain pending. Browser export includes JSON and a printable report. Evidence hashes link saved decisions to the exact report.

## Reviewing unflagged areas

Use **External alerts outside flags** to see sites where two or more of GLAD, RADD and DETER overlap on a scored forest pixel that the detector left unflagged. The cyan overlay counts each provider once, uses the A–C interval and excludes obscured pixels. Different feeds can represent different dates, sensors or disturbance types. DETER can include burn scars. These data provide a second look only. They neither change the model flags nor increase the estimated area. Cases with insufficient imagery retain their quality hold.

Use `python -m scripts.forest_audit build/forest-review datasets` to regenerate audit.csv. Pass `--previous` with an older bundle directory to verify the original model scores, RGB and non-radar layers are unchanged. Radar is checked against the new common support mask. Blank values are unavailable. For the 100 July sites each reference pixel belongs to one stage. The 2025–26 sites have no 2024 comparison label.

In the December 27 snapshot the two held-out regions contain 11,336 mapped reference pixels. The baseline excluded 5,599 before scoring. Of 5,737 eligible positives, the model flagged 1,413 and missed 4,324. The extra layer covers 2,478 of those misses. That overlap is a retrospective diagnostic. The model recall remains 24.63% among eligible pixels. The share of all mapped pixels flagged is 12.46%. Only one held-out region has positives. Keep the geographic splits fixed and use the validation split for baseline and threshold selection.

The audit rebuilds each labeled stack from local sources and checks every array against the saved evaluation inputs. Each excluded mapped pixel is counted at the first failed gate in this order.

| Baseline exclusion | Held-out pixels |
| --- | ---: |
| Invalid first observation | 0 |
| First observation outside Sentinel-2 vegetation class | 127 |
| Initial NDVI below 0.55 | 1,012 |
| Hansen loss before the first observation year | 4,456 |
| Year 2000 canopy below 30% or missing | 2 |
| Earlier INPE clearing, nonforest or water | 2 |

These six counts partition the 5,599 exclusions. Several rules may apply to the same pixel. Possible explanations include regrowth, repeat disturbance and registration differences.
