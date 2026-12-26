# July site imagery

From the repository root with imagery/requirements.txt installed, run

```powershell
python -m imagery.fetch_index
python -m imagery.align BR051 --root datasets/july_256
```

Repeat the second command with BR012 and BR021. The downloader reads the shared [site index](../frontend/src/sites.json). Each center, platform, MGRS tile and UTC date must select one [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a) item. The time in the frontend label can differ from the catalog time. Keep the label as index_scene_id and use the catalog stac_id and acquired_utc for provenance. Never copy an acquisition date into alert_date.

The default July crop is 256 × 256 pixels at 10 m. This inferred footprint reproduces the README's BR051 vegetation percentages to one decimal place. It is not a surveyed boundary. The installer sites retain their own 512-pixel grids. For additional context use `--size 512` on the fetch command and `--root datasets/july_512` on alignment. Keep separate output directories when comparing footprints.

The downloader caches STAC metadata and small raster windows under datasets/july_SIZE. Reruns read cached files. Images use B02, B03, B04, B08, visual and SCL. SCL uses nearest-neighbor resampling. Other layers use bilinear resampling. Reflectance band values remain in source digital numbers. Consult each item.json before applying offsets. SCL 4 includes crops and grass, so this comparison cannot establish forest loss.

Contains modified Copernicus Sentinel data (2023–2025).
