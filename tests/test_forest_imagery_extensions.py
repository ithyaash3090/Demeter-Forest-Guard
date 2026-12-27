"""Tests covering issues #151, #152, #153, and #154."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.warp import transform_geom

from imagery.context import separate_land_intersections
from imagery.forest_baseline import audit_ten_july_regions, build_forest_baseline_mask
from imagery.radar import Sentinel1Observation, evaluate_same_orbit_radar
from imagery.spectral import (
    align_and_compute_case_spectra,
    audit_catalogue_spectral_gaps,
    compute_ndvi_and_nbr,
)


def _write_gtiff(path: Path, data: np.ndarray, *, transform: Affine, crs: str = "EPSG:32721") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        width=data.shape[1],
        height=data.shape[0],
        dtype=data.dtype,
        transform=transform,
        crs=crs,
    ) as dst:
        dst.write(data, 1)


class SpectralAndBaselineTests(unittest.TestCase):
    def test_ndvi_nbr_exclusions_for_shadows_nodata_and_zero_denominators(self):
        red = np.array([[1000, 1000, 0, 1000], [1000, 1000, 1000, 1000]], dtype=np.uint16)
        nir = np.array([[3000, 3000, 0, 2500], [3000, 3000, 3000, 3000]], dtype=np.uint16)
        swir2 = np.array([[1000, 1000, 1000, 0], [1000, 1000, 1000, 1000]], dtype=np.uint16)
        scl = np.array([[4, 3, 4, 4], [8, 0, 4, 6]], dtype=np.uint8)

        out = compute_ndvi_and_nbr(red=red, nir=nir, swir2=swir2, scl=scl)
        # Only (0,0) and (1,2) and (1,3 water is SCL 6 usable) have positive finite bands.
        self.assertTrue(out["ndvi_valid"][0, 0])
        self.assertTrue(out["nbr_valid"][0, 0])
        # (0,1) cloud shadow SCL=3 excluded
        self.assertFalse(out["ndvi_valid"][0, 1])
        self.assertFalse(out["nbr_valid"][0, 1])
        # (0,2) zero red/nir denominator excluded
        self.assertFalse(out["ndvi_valid"][0, 2])
        # (0,3) zero swir2 excluded from NBR even though NDVI is valid
        self.assertTrue(out["ndvi_valid"][0, 3])
        self.assertFalse(out["nbr_valid"][0, 3])
        # (1,0) cloud SCL=8 and (1,1) nodata SCL=0 excluded
        self.assertFalse(out["usable"][1, 0])
        self.assertFalse(out["usable"][1, 1])

    def test_case_alignment_and_102_catalogue_gap_audit(self):
        transform = Affine(10, 0, 500000, 0, -10, 9000000)
        grid = {"crs": "EPSG:32721", "size": [4, 4], "transform": [10, 0, 500000, 0, -10, 9000000]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = []
            for role, day in (("A", "2023-07-12"), ("B", "2024-07-21"), ("C", "2025-07-21")):
                for name, val in (("red", 1000), ("nir", 3000), ("swir2", 1200)):
                    _write_gtiff(root / role / f"{name}.tif", np.full((4, 4), val, dtype=np.uint16), transform=transform)
                scl_data = np.full((4, 4), 4, dtype=np.uint8)
                if role == "C":
                    scl_data[0, :] = 8
                _write_gtiff(root / role / "scl.tif", scl_data, transform=transform)
                frame = {
                    "role": role,
                    "acquired": day,
                    "stac_id": f"S2_{role}",
                    "grid": grid,
                    "red": f"{role}/red.tif",
                    "nir": f"{role}/nir.tif",
                    "scl": f"{role}/scl.tif",
                }
                if role != "C":
                    frame["swir2"] = f"{role}/swir2.tif"
                frames.append(frame)

            res = align_and_compute_case_spectra(case_id="BR051", frames=frames, base_dir=root)
            self.assertEqual(res.source_gaps_by_date["2025-07-21"], ["swir2"])
            self.assertEqual(res.joint_usable_pixels, 0)

        audit = audit_catalogue_spectral_gaps()
        self.assertEqual(audit["total_sites"], 102)
        self.assertTrue(audit["sites"]["BR051"]["chronology_ok"])

    def test_forest_baseline_exclusions_and_ten_july_regions(self):
        tc = np.array([[80, 90, 20, 85], [75, 80, 90, 60]], dtype=np.uint8)
        ly = np.array([[0, 22, 0, 0], [0, 0, 0, 24]], dtype=np.uint8)
        scl = np.array([[4, 4, 5, 6], [4, 8, 4, 4]], dtype=np.uint8)
        prodes = np.array([[False, False, False, False], [True, False, False, False]])

        eligible, _, summary = build_forest_baseline_mask(
            case_id="BR051",
            baseline_year=2023,
            treecover_pct=tc,
            hansen_lossyear=ly,
            scl=scl,
            prodes_prior_clearing=prodes,
            input_hashes={"treecover": "abc123"},
        )
        # (0,1) excluded by Hansen prior clearing (2022 < 2023), (0,2) non-forest (<30),
        # (0,3) water (SCL=6), (1,0) PRODES prior clearing, (1,1) cloud. Only (0,0), (1,2), (1,3) eligible.
        self.assertEqual(summary.eligible_forest_pixels, 3)
        self.assertEqual(summary.excluded_prior_clearing_pixels, 2)
        self.assertEqual(summary.excluded_water_pixels, 1)
        self.assertEqual(summary.excluded_non_forest_pixels, 1)
        self.assertTrue(eligible[0, 0])
        self.assertFalse(eligible[0, 1])

        regions = audit_ten_july_regions()
        self.assertEqual(regions["region_count"], 10)
        self.assertEqual(regions["total_july_sites"], 100)
        self.assertTrue(regions["br051_region_verified"])

    def test_separate_conservation_and_indigenous_land_intersections(self):
        grid = {"crs": "EPSG:32631", "transform": [10, 0, 500000, 0, -10, 20], "size": [2, 2]}
        hit_poly = transform_geom(
            "EPSG:32631",
            "EPSG:4326",
            {"type": "Polygon", "coordinates": [[(500000, 0), (500010, 0), (500010, 20), (500000, 20), (500000, 0)]]},
        )
        miss_poly = transform_geom(
            "EPSG:32631",
            "EPSG:4326",
            {"type": "Polygon", "coordinates": [[(501000, 0), (501010, 0), (501010, 20), (501000, 20), (501000, 0)]]},
        )
        res = separate_land_intersections(grid, conservation_polygons=[hit_poly], indigenous_polygons=[miss_poly])
        self.assertEqual(res["conservation_units"]["pixels"], 2)
        self.assertEqual(res["indigenous_lands"]["pixels"], 0)
        unknown = separate_land_intersections(grid)
        self.assertIsNone(unknown["conservation_units"])
        self.assertIsNone(unknown["indigenous_lands"])

    def test_same_orbit_sentinel1_radar_validation_and_holds(self):
        t = (10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0)
        before = Sentinel1Observation(
            acquired="2026-09-14",
            relative_orbit=61,
            pass_direction="DESCENDING",
            crs="EPSG:32722",
            transform=t,
            shape=(4, 4),
            vv_db=np.full((4, 4), -8.0),
            vh_db=np.full((4, 4), -14.0),
            layover_shadow_mask=np.zeros((4, 4), dtype=bool),
            nodata_mask=np.zeros((4, 4), dtype=bool),
        )
        after_vh = np.full((4, 4), -14.0)
        after_vh[0, :] = -17.5
        layover = np.zeros((4, 4), dtype=bool)
        layover[3, 0] = True
        after = Sentinel1Observation(
            acquired="2026-12-08",
            relative_orbit=61,
            pass_direction="DESCENDING",
            crs="EPSG:32722",
            transform=t,
            shape=(4, 4),
            vv_db=np.full((4, 4), -8.0),
            vh_db=after_vh,
            layover_shadow_mask=layover,
            nodata_mask=np.zeros((4, 4), dtype=bool),
        )
        res = evaluate_same_orbit_radar(
            case_id="para_hotspot_xingu",
            optical_queue_state="needs_clearer_imagery",
            before=before,
            after=after,
        )
        self.assertTrue(res.radar_validated)
        self.assertTrue(res.preserve_optical_hold)
        self.assertEqual(res.changed_pixels, 4)
        self.assertEqual(res.layover_excluded_pixels, 1)

        mismatch = Sentinel1Observation(**{**after.__dict__, "relative_orbit": 99})
        with self.assertRaises(ValueError):
            evaluate_same_orbit_radar(
                case_id="para_hotspot_xingu",
                optical_queue_state="needs_clearer_imagery",
                before=before,
                after=mismatch,
            )


if __name__ == "__main__":
    unittest.main()
