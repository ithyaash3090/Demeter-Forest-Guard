"""Render offset-corrected Earth Search July windows like the Brazil RGB archive."""

import re
from xml.etree import ElementTree

from PIL import Image


CHANNELS = ("B04_red", "B03_green", "B02_blue")
WHITE = 2500
LUT = bytes(round(255 * (dn / WHITE) ** (2 / 3)) for dn in range(WHITE + 1))


def grid_and_scene(image):
    # The fetcher writes a north-up GeoTIFF and GDAL scene/source tags.
    tags = image.tag_v2
    metadata = ElementTree.fromstring(tags.get(42112, "<GDALMetadata/>"))
    scene = metadata.findtext("Item[@name='scene']")
    grid = tuple(tags.get(key) for key in (33550, 33922, 34735))
    if not scene or not all(grid) or grid[0][:2] != (10, 10) or 34264 in tags:
        raise ValueError("Expected a tagged 10 m July window")
    return (image.size, grid, scene), metadata.findtext("Item[@name='source']", "")


def render_july(path, frame):
    """Keep RGB-only staging usable with Pillow and no rasterio dependency."""
    with Image.open(path) as visual:
        expected, _ = grid_and_scene(visual)
    scene = expected[2]
    label = re.fullmatch(r"(S2[A-Z])_T(\d{2}[A-Z]{3})_(\d{8})T\d{6}_L2A", frame["stac_id"])
    if (not label or label[3] != frame["acquired"].replace("-", "")
            or not re.fullmatch(f"{label[1]}_{label[2]}_{label[3]}_[0-9]+_L2A", scene)):
        raise ValueError("July scene differs from index")
    channels = []
    for band in CHANNELS:
        with Image.open(path.with_name(band + ".tif")) as image:
            identity, url = grid_and_scene(image)
            if identity != expected or image.mode not in ("I;16", "I;16B"):
                raise ValueError(f"Misaligned or invalid July band {band}")
            if not url.endswith(f"/{scene}/{band[:3]}.tif"):
                raise ValueError(f"Unexpected source for {band}")
            values = image.get_flattened_data() if hasattr(image, "get_flattened_data") else image.getdata()
            pixels = bytes(LUT[min(dn, WHITE)] for dn in values)
            channels.append(Image.frombytes("L", image.size, pixels))
    return Image.merge("RGB", channels)
