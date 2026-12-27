"""Cache only required GFC 2024 v1.12 windows, preserving the native grid."""

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rasterio
from rasterio.windows import Window, from_bounds

from .forest_sources import catalog, regions


def tile(box):
    x, y, right, top = box
    west = math.floor(x / 10) * 10
    north = math.ceil(top / 10) * 10
    if right > west + 10 or y < north - 10:
        raise ValueError("Region spans multiple Hansen tiles")
    return f"{abs(north):02d}{'S' if north < 0 else 'N'}_{abs(west):03d}W"


def cache(job):
    folder, box, layer = job
    path = folder / (layer + ".tif")
    if path.is_file():
        return
    url = (
        "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/"
        f"Hansen_GFC-2024-v1.12_{layer}_{tile(box)}.tif"
    )
    with (
        rasterio.Env(
            GDAL_HTTP_MAX_RETRY="3",
            GDAL_HTTP_TIMEOUT="60",
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        ),
        rasterio.open(url) as src,
    ):
        win = from_bounds(*box, src.transform)
        w = Window(
            math.floor(win.col_off),
            math.floor(win.row_off),
            math.ceil(win.width) + 1,
            math.ceil(win.height) + 1,
        )
        data = src.read(1, window=w)
        part = path.with_suffix(".part")
        with rasterio.open(
            part,
            "w",
            driver="GTiff",
            width=data.shape[1],
            height=data.shape[0],
            count=1,
            crs=src.crs,
            dtype=data.dtype,
            compress="deflate",
            transform=src.window_transform(w),
        ) as dest:
            dest.write(data, 1)
            dest.update_tags(source=url)
        part.replace(path)
        print(path, flush=True)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                cache,
                [
                    (data / "forest" / g, b, l)
                    for g, b in regions(catalog(data))
                    for l in ("treecover2000", "lossyear")
                ],
            )
        )
