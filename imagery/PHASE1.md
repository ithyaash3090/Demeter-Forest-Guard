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

Open clear.zip or cloudy.zip under build/phase1/para_hotspot_xingu. Unpack before serving. Resolve relative paths from case.json. The archives share a case ID. Cache them separately by followup and verify the SHA-256 hashes of the 33 assets when class maps are included (30 for earlier previews). The cloud overlay uses white with partial opacity. The binary cloud mask uses 255 for cloud. The validity mask uses 255 for usable, including SCL 7 to match the installer. Shadows are invalid but separate from clouds.

| Role | Original STAC scene | Valid pixels | Cloud pixels |
| --- | --- | ---: | ---: |
| A | S2A_22MDB_20250812_0_L2A | 100.00% | 0.00% |
| B | S2C_22MDB_20260914_0_L2A | 99.99% | 0.00% |
| C clear | S2A_22MDB_20260926_0_L2A | 97.99% | 0.64% |
| C cloudy | S2B_22MDB_20261208_0_L2A | 0.00% | 99.81% |

Open `index.html` after extraction to compare the three dates offline. Switch between RGB, usability, cloud and scene classes. Select a point to compare it across all dates. Arrow keys move one pixel at a time. It also links to the evidence manifest.

These are whole-tile statistics for this download. The follow-up gate in later phases uses the initially flagged pixels. The grid is 512 × 512 pixels in EPSG:32722, 10 m per pixel. Resampling Sentinel-2 classifications to this grid does not improve their native resolution. Matching grids alone cannot rule out residual shifts in the imagery.

Contains modified Copernicus Sentinel data (2025, 2026) via [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a). There is no independent alert date or verified field outcome in this sample.

## July sites and API handoff

After the four imagery changes are available, run `python -m imagery.fetch_index` and `python -m imagery.align BR051 --root datasets/july_256`. Repeat the preview, package and validation commands above with `build/phase1/BR051/clear`. Use the same steps for BR012 and BR021. Add `--index frontend/src/sites.json --verify-files` to the contract command. Use the 256-pixel July comparison separately from the 512-pixel installer examples.

The case manifest intentionally leaves the alert date null. To produce a separate dated handoff for the backend, run `python -m imagery.handoff FOLDER --source-id REPORT_ID --report-date YYYY-MM-DD` using an independent report. The command prints JSON without changing case.json. The current backend contract requires a report date distinct from all acquisition dates. Only the A/B mask intersection is available at this stage. Unknown follow-up evidence keeps the case out of ranking. The API's simulated seed metrics remain separate.

## Single-command build

With all four imagery PRs together and local inputs installed, run `python -m imagery.phase1 BR051`. For the alternate cloudy sample use `python -m imagery.phase1 para_hotspot_xingu --cloudy`. Each run checks the grid, validates metadata, rebuilds the ZIP, extracts it into a temporary directory and checks every digest. Use `python -m unittest discover -s tests -v` to exercise the same path on a miniature offline fixture without any satellite downloads.

The single-command build follows the shared index by default. Xingu currently selects the December cloudy acquisition, and Tumucumaque selects the October clear acquisition. Use `--clear` or `--cloudy` to request an installer alternative. A different follow-up never changes the original index. The July sites have one C date each.
