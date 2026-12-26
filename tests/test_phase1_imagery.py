"""Exercise all four Phase 1 changes together when present in the checkout."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from imagery.phase1 import run


@unittest.skipUnless(all(find_spec(f"imagery.{name}") for name in ("align", "previews", "contract")),
                     "Needs P1-T1, T2 and T3 in this checkout")
class IntegrationTests(unittest.TestCase):
    def test_three_dates_to_archive(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from imagery.align import BANDS

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            observations = {}
            for year, role in enumerate(("A_before", "B_alert", "C_clear"), 2023):
                folder = root / "sentinel2" / "TEST" / role
                folder.mkdir(parents=True)
                observations[role] = dict(datetime=f"{year}-07-12T14:45:00Z",
                                          stac_id=f"S2A_20LLQ_{year}0712_0_L2A")
                for key, name in BANDS.items():
                    dtype = "uint8" if key in ("rgb", "scl") else "uint16"
                    size = 4 if key == "scl" else 8
                    count = 3 if key == "rgb" else 1
                    pixels = np.full((count, size, size), 4, dtype=dtype)
                    if key == "scl" and role == "C_clear":
                        pixels[:, :2] = 9
                    with rasterio.open(folder / name, "w", driver="GTiff", dtype=dtype,
                                       height=size, width=size, count=count, crs="EPSG:32720",
                                       transform=from_origin(380000, 8900000, 80/size, 80/size)) as dst:
                        dst.write(pixels)
            catalog = {"sites": [{"site_id": "TEST", "observations": observations}]}
            (root / "manifest.json").write_text(json.dumps(catalog))
            archive = run("TEST", root, root / "results")
            with ZipFile(archive) as files:
                manifest = json.loads(files.read("case.json"))
                self.assertEqual(len(files.namelist()), 35)
                self.assertEqual(manifest["frames"][2]["cloud_pixels"], 32)
                self.assertEqual(manifest["frames"][2]["valid_fraction"], 0.5)
                self.assertIsNone(manifest["alert_date"])
            original = archive.read_bytes()
            self.assertEqual(run("TEST", root, root / "results").read_bytes(), original)


class RoutingTests(unittest.TestCase):
    def test_july_and_cloudy_installer_can_share_one_index(self):
        from imagery.phase1 import resolve_inputs
        index = {"BR051": {}, "xingu": {"frames": [{}, {}, {"stac_id": "C2"}]}}
        with TemporaryDirectory() as tmp:
            datasets = Path(tmp)
            folder = datasets / "brazil_hackathon"
            folder.mkdir()
            obs = dict(C_clear=dict(stac_id="C1", datetime="2026-09-26T12:00:00Z"),
                       C_cloudy=dict(stac_id="C2"))
            (folder / "manifest.json").write_text(json.dumps(
                {"sites": [dict(site_id="xingu", observations=obs)]}))
            self.assertEqual(resolve_inputs("xingu", index, None, datasets), (folder, True, index))
            _, cloudy, alt = resolve_inputs("xingu", index, "clear", datasets)
            self.assertFalse(cloudy)
            self.assertEqual(alt["xingu"]["frames"][2]["stac_id"], "C1")
            self.assertEqual(index["xingu"]["frames"][2]["stac_id"], "C2")
            self.assertEqual(resolve_inputs("BR051", index)[0].name, "july_256")
            with self.assertRaises(ValueError):
                resolve_inputs("BR051", index, "cloudy")
            index["xingu"]["frames"][2]["stac_id"] = "missing"
            with self.assertRaises(ValueError):
                resolve_inputs("xingu", index, None, datasets)
