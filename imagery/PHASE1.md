# Phase 1 imagery handoff

Use the [team dataset setup](../README.md#local-dataset-setup-for-all-teammates) first. The full sequence requires the four Phase 1 imagery changes together. Each PR targets main separately. The packaging command reads previews.json from the preview step.

```powershell
python -m imagery.align para_hotspot_xingu
python -m imagery.align para_hotspot_xingu --cloudy
foreach ($variant in "clear","cloudy") {
    $folder = "build/phase1/para_hotspot_xingu/$variant"
    python -m imagery.previews $folder
    python -m imagery.bundle $folder
    python -m imagery.contract "$folder/case.json"
}
```

Open clear.zip or cloudy.zip under build/phase1/para_hotspot_xingu. Unpack before serving. Resolve relative paths from case.json. The archives share a case ID. Cache them separately by followup and verify the SHA-256 hashes of the 30 assets. The cloud overlay uses white with partial opacity. The binary cloud mask uses 255 for cloud. The validity mask uses 255 for usable, including SCL 7 to match the installer. Shadows are invalid but separate from clouds.

| Role | Original STAC scene | Valid pixels | Cloud pixels |
| --- | --- | ---: | ---: |
| A | S2A_22MDB_20250812_0_L2A | 100.00% | 0.00% |
| B | S2C_22MDB_20260914_0_L2A | 99.99% | 0.00% |
| C clear | S2A_22MDB_20260926_0_L2A | 97.99% | 0.64% |
| C cloudy | S2B_22MDB_20261208_0_L2A | 0.00% | 99.81% |

Open `index.html` after extraction to compare the three dates offline. The preview shows the RGB image, usable pixels and cloud pixels on separate rows. It also links to the evidence manifest.

These are whole-tile statistics for this download. The follow-up gate in later phases uses the initially flagged pixels. The grid is 512 × 512 pixels in EPSG:32722, 10 m per pixel. Resampling Sentinel-2 classifications to this grid does not improve their native resolution. Matching grids alone cannot rule out residual shifts in the imagery.

Contains modified Copernicus Sentinel data (2025, 2026) via [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a). There is no independent alert date or verified field outcome in this sample.
