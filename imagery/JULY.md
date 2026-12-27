# July site imagery

From the repository root with imagery/requirements.txt installed, run

```powershell
python -m imagery.fetch_index
python -m imagery.align BR051 --root datasets/july_256
```

Repeat the second command with BR012 and BR021. The downloader reads the shared [site index](../frontend/src/sites.json). Each center, platform, MGRS tile and UTC date must select one [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a) item. The time in the frontend label can differ from the catalog time. Keep the label as index_scene_id and use the catalog stac_id and acquired_utc for provenance. Never copy an acquisition date into alert_date.

The default July crop is 256 × 256 pixels at 10 m. This inferred footprint reproduces the README's BR051 vegetation percentages to one decimal place. It is not a surveyed boundary. The installer sites retain their own 512-pixel grids. For additional context use `--size 512` on the fetch command and `--root datasets/july_512` on alignment. Keep separate output directories when comparing footprints.

The downloader caches STAC metadata and small raster windows under datasets/july_SIZE. Reruns read cached files. Images use B02, B03, B04, B08, visual and SCL. SCL uses nearest-neighbor resampling. Other layers use bilinear resampling. Reflectance band values remain in source digital numbers. Consult each item.json before applying offsets. SCL 4 includes crops and grass, so this comparison cannot establish forest loss.

## Browser rendering and release parity

For the July 256-pixel Earth Search crops, the browser preview uses the
offset-corrected B04, B03 and B02 values in RGB order. For each channel,
compute `round(255 * min(DN / 2500, 1) ** (2 / 3))`. This display transform
reproduced the archived previews across nine acquisitions. PNG compression
level 3 also reproduced their file hashes in the tested environment.
The vendor visual TIFF has a different tone curve. Its original bytes stay
intact, as do the reflectance, NDVI and classification rasters.

Run `python -m scripts.stage_frontend_previews` before rebuilding the UI.
The detector reads the exact staged RGB pixels and uses SCL on the source
grid. The full Sentinel-2 archive, when available, supplies its own prepared
PNGs. The Xingu and Tumucumaque imagery keeps its original preview profile.
Use the [device check](DEVICE_CHECK.md) to compare the local files and the
published release. A change in tone mapping can change RGB threshold counts
without any shift in location.

Contains modified Copernicus Sentinel data (2023–2025).
