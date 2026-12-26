"""Unit tests for Phase 2 Task 4 A < B < C chronology and misaligned-grid rejection."""

import tempfile
import unittest
from pathlib import Path

from backend.db import get_case_detail, get_connection, init_db, upsert_case
from backend.validation import validate_frame_sequence_and_grid
from imagery.evidence import validate_sequence


def _valid_frames() -> list[dict]:
    grid = {
        "crs": "EPSG:32721",
        "size": [512, 512],
        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
        "pixel_size_m": 10.0,
    }
    return [
        {"role": "A", "acquired": "2024-07-01", "grid": dict(grid), "image": "A.png", "valid": "A-valid.png"},
        {"role": "B", "acquired": "2025-07-01", "grid": dict(grid), "image": "B.png", "valid": "B-valid.png"},
        {"role": "C", "acquired": "2026-07-01", "grid": dict(grid), "image": "C.png", "valid": "C-valid.png"},
    ]


class Phase2ValidationTests(unittest.TestCase):
    def test_accepts_valid_chronological_aligned_frames(self) -> None:
        frames = _valid_frames()
        validate_frame_sequence_and_grid(frames)
        validate_sequence(frames)

    def test_rejects_non_increasing_dates_and_invalid_role_orders(self) -> None:
        equal_ab = _valid_frames()
        equal_ab[1]["acquired"] = "2024-07-01"
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(equal_ab)

        reversed_bc = _valid_frames()
        reversed_bc[2]["acquired"] = "2025-06-15"
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(reversed_bc)

        swapped_roles = _valid_frames()
        swapped_roles[1]["role"], swapped_roles[2]["role"] = "C", "B"
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(swapped_roles)

        skipped_b = [_valid_frames()[0], _valid_frames()[2]]
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(skipped_b)

    def test_rejects_misaligned_crs_size_and_transform(self) -> None:
        bad_crs = _valid_frames()
        bad_crs[2]["grid"] = {**bad_crs[2]["grid"], "crs": "EPSG:32722"}
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(bad_crs)

        bad_size = _valid_frames()
        bad_size[1]["grid"] = {**bad_size[1]["grid"], "size": [256, 256]}
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(bad_size)

        shifted_origin = _valid_frames()
        shifted_origin[2]["grid"] = {
            **shifted_origin[2]["grid"],
            "transform": [10.0, 0.0, 500010.0, 0.0, -10.0, 9000000.0],
        }
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(shifted_origin)

        zero_scale = _valid_frames()
        zero_scale[0]["grid"] = {
            **zero_scale[0]["grid"],
            "transform": [0.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
        }
        with self.assertRaises(ValueError):
            validate_frame_sequence_and_grid(zero_scale)

    def test_upsert_case_rejects_misaligned_grid_without_corrupting_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            init_db(db_path)

            valid_payload = {
                "case_id": "GRID-TEST-01",
                "title": "Aligned grid test case",
                "source": "simulated",
                "source_id": "GRID-ALERT-01",
                "version": 1,
                "alert_date": "2025-07-05",
                "metrics": {
                    "coverage_ab": 1.0,
                    "coverage_followup": 0.9,
                    "persistence": 0.85,
                    "flagged": 100,
                    "visible": 90,
                    "persistent": 76,
                    "state": "eligible",
                },
                "frames": _valid_frames(),
            }
            with get_connection(db_path) as conn:
                upsert_case(conn, valid_payload)

            bad_payload = {
                **valid_payload,
                "frames": [
                    _valid_frames()[0],
                    _valid_frames()[1],
                    {
                        **_valid_frames()[2],
                        "grid": {**_valid_frames()[2]["grid"], "size": [128, 128]},
                    },
                ],
            }
            with self.assertRaises(ValueError), get_connection(db_path) as conn:
                upsert_case(conn, bad_payload)

            with get_connection(db_path) as conn:
                saved = get_case_detail(conn, "GRID-TEST-01")
                self.assertIsNotNone(saved)
                assert saved is not None
                self.assertEqual(saved.frames[2].grid.size, [512, 512])


if __name__ == "__main__":
    unittest.main()
