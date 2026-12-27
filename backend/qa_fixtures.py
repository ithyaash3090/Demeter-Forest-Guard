"""Independent synthetic geospatial and triage fixtures for clean-DB QA."""

from __future__ import annotations

from copy import deepcopy


def build_independent_utm_grid(
    *,
    crs: str = "EPSG:32720",
    easting: float = 450000.0,
    northing: float = 8950000.0,
    size: int = 256,
    pixel_size_m: float = 10.0,
) -> dict[str, object]:
    """Build an aligned projected UTM grid specification independent of seed defaults."""
    return {
        "crs": crs,
        "size": [size, size],
        "transform": [pixel_size_m, 0.0, easting, 0.0, -pixel_size_m, northing],
        "pixel_size_m": pixel_size_m,
    }


def _three_date_frames(grid: dict[str, object], prefix: str, *, include_c: bool = True) -> list[dict]:
    frames = [
        {
            "role": "A",
            "acquired": "2024-06-15",
            "stac_id": f"{prefix}-S2A-20240615",
            "grid": deepcopy(grid),
            "image": f"/evidence/{prefix}/A-2024-06-15.png",
            "valid": f"/evidence/{prefix}/A-2024-06-15-valid.png",
        },
        {
            "role": "B",
            "acquired": "2025-07-02",
            "stac_id": f"{prefix}-S2B-20250702",
            "grid": deepcopy(grid),
            "image": f"/evidence/{prefix}/B-2025-07-02.png",
            "valid": f"/evidence/{prefix}/B-2025-07-02-valid.png",
        },
    ]
    if include_c:
        frames.append(
            {
                "role": "C",
                "acquired": "2026-06-20",
                "stac_id": f"{prefix}-S2A-20260620",
                "grid": deepcopy(grid),
                "image": f"/evidence/{prefix}/C-2026-06-20.png",
                "valid": f"/evidence/{prefix}/C-2026-06-20-valid.png",
            }
        )
    return frames


def build_independent_ingest_fixtures() -> list[dict]:
    """Return four independent clean-DB case payloads spanning every queue state."""
    acre_grid = build_independent_utm_grid(crs="EPSG:32719", easting=520000.0, northing=8980000.0)
    ro_grid = build_independent_utm_grid(crs="EPSG:32720", easting=410000.0, northing=8890000.0)
    am_grid = build_independent_utm_grid(crs="EPSG:32720", easting=610000.0, northing=9310000.0)
    mt_grid = build_independent_utm_grid(crs="EPSG:32721", easting=590000.0, northing=8740000.0)

    return [
        {
            "case_id": "IND-ACRE-01",
            "site_id": "IND-ACRE-01",
            "title": "Independent Acre clear-cut cluster (missing protected-area context)",
            "source": "GFW Integrated Alerts",
            "source_id": "IND-GFW-2025-801",
            "version": 1,
            "alert_date": "2025-07-10",
            "latitude": -9.9740,
            "longitude": -67.8100,
            "hectares": None,
            "model_score": 0.90,
            "calibrated_confidence": None,
            "confidence_available": False,
            "protected_area": None,
            "protected_area_overlap": None,
            "nearby_fire_count": 2,
            "overlays": {
                "outline": "/evidence/IND-ACRE-01/outline.png",
                "change": "/evidence/IND-ACRE-01/change.png",
                "heatmap": "/evidence/IND-ACRE-01/heatmap.png",
            },
            "metrics": {
                "coverage_ab": 0.94,
                "coverage_followup": 0.88,
                "persistence": 0.84,
                "flagged": 320,
                "visible": 282,
                "persistent": 237,
                "state": "eligible",
            },
            "frames": _three_date_frames(acre_grid, "IND-ACRE-01", include_c=True),
            "alerts": [
                {
                    "source_alert_id": "IND-A1",
                    "source": "GFW",
                    "alert_date": "2025-07-10",
                    "latitude": -9.9740,
                    "longitude": -67.8100,
                    "changed_pixels": 160,
                    "ndvi_drop": -0.34,
                },
                {
                    "source_alert_id": "IND-A2",
                    "source": "GFW",
                    "alert_date": "2025-07-10",
                    "latitude": -9.9745,
                    "longitude": -67.8105,
                    "changed_pixels": 90,
                    "ndvi_drop": -0.29,
                },
                {
                    "source_alert_id": "IND-A3",
                    "source": "PRODES",
                    "alert_date": "2025-07-18",
                    "latitude": -9.9752,
                    "longitude": -67.8110,
                    "changed_pixels": 70,
                    "ndvi_drop": -0.31,
                },
            ],
        },
        {
            "case_id": "IND-RO-HELD-02",
            "site_id": "IND-RO-HELD-02",
            "title": "Independent Rondonia low A-B usable tile gate (68%)",
            "source": "PRODES",
            "source_id": "IND-PRODES-2025-802",
            "version": 1,
            "alert_date": "2025-07-12",
            "latitude": -10.4200,
            "longitude": -62.9100,
            "model_score": 0.85,
            "confidence_available": False,
            "protected_area": "Outside protected unit",
            "protected_area_overlap": False,
            "nearby_fire_count": 0,
            "metrics": {
                "coverage_ab": 0.68,
                "coverage_followup": 0.92,
                "persistence": 0.87,
                "flagged": 150,
                "visible": 138,
                "persistent": 120,
                "state": "needs_clearer_imagery",
            },
            "frames": _three_date_frames(ro_grid, "IND-RO-HELD-02", include_c=True),
            "alerts": [
                {
                    "source_alert_id": "IND-R1",
                    "source": "PRODES",
                    "alert_date": "2025-07-12",
                    "latitude": -10.4200,
                    "longitude": -62.9100,
                    "changed_pixels": 150,
                    "ndvi_drop": -0.22,
                }
            ],
        },
        {
            "case_id": "IND-AM-NOC-03",
            "site_id": "IND-AM-NOC-03",
            "title": "Independent Amazonas missing follow-up C acquisition",
            "source": "DETER-B",
            "source_id": "IND-DETER-2025-803",
            "version": 1,
            "alert_date": "2025-07-14",
            "latitude": -6.1200,
            "longitude": -61.8400,
            "model_score": 0.77,
            "confidence_available": False,
            "protected_area": None,
            "nearby_fire_count": 0,
            "metrics": {
                "coverage_ab": 0.95,
                "coverage_followup": None,
                "persistence": None,
                "flagged": 210,
                "visible": None,
                "persistent": None,
                "state": "needs_clearer_imagery",
            },
            "frames": _three_date_frames(am_grid, "IND-AM-NOC-03", include_c=False),
            "alerts": [
                {
                    "source_alert_id": "IND-M1",
                    "source": "DETER-B",
                    "alert_date": "2025-07-14",
                    "latitude": -6.1200,
                    "longitude": -61.8400,
                    "changed_pixels": 210,
                }
            ],
        },
        {
            "case_id": "IND-MT-EMPTY-04",
            "site_id": "IND-MT-EMPTY-04",
            "title": "Independent Mato Grosso empty initial mask (never auto-dismiss)",
            "source": "GFW Integrated Alerts",
            "source_id": "IND-GFW-2025-804",
            "version": 1,
            "alert_date": "2025-07-15",
            "latitude": -11.6100,
            "longitude": -55.4300,
            "model_score": None,
            "confidence_available": False,
            "protected_area": None,
            "nearby_fire_count": 0,
            "metrics": {
                "coverage_ab": 0.96,
                "coverage_followup": 0.94,
                "persistence": None,
                "flagged": 0,
                "visible": 0,
                "persistent": 0,
                "state": "open_review",
            },
            "frames": _three_date_frames(mt_grid, "IND-MT-EMPTY-04", include_c=True),
            "alerts": [
                {
                    "source_alert_id": "IND-T1",
                    "source": "GFW",
                    "alert_date": "2025-07-15",
                    "latitude": -11.6100,
                    "longitude": -55.4300,
                    "changed_pixels": 0,
                }
            ],
        },
    ]


def build_independent_alert_batch() -> dict:
    """Return an independent clustering batch with 1 dense cluster and 2 isolated outliers."""
    return {
        "radius_m": 500.0,
        "window_days": 14,
        "alerts": [
            {
                "source_alert_id": "QA-C1",
                "source": "GFW",
                "alert_date": "2026-08-01",
                "latitude": -8.1000,
                "longitude": -63.5000,
            },
            {
                "source_alert_id": "QA-C2-SAMEDATE",
                "source": "DETER",
                "alert_date": "2026-08-01",
                "latitude": -8.1012,
                "longitude": -63.5008,
            },
            {
                "source_alert_id": "QA-C3-FOLLOW",
                "source": "PRODES",
                "alert_date": "2026-08-09",
                "latitude": -8.1020,
                "longitude": -63.5015,
            },
            {
                "source_alert_id": "QA-ISO-DISTANT",
                "source": "GFW",
                "alert_date": "2026-08-04",
                "latitude": -8.1900,
                "longitude": -63.5000,
            },
            {
                "source_alert_id": "QA-ISO-LATE",
                "source": "GFW",
                "alert_date": "2026-08-29",
                "latitude": -8.1002,
                "longitude": -63.5001,
            },
        ],
    }
