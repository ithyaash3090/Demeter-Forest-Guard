import unittest

from imagery.contract import validate_case


def sample():
    frames = []
    for i, role in enumerate("ABC"):
        frames.append(dict(
            role=role, acquired=f"202{3+i}-07-01", stac_id=f"S2A_22MDB_202{3+i}0701_0_L2A",
            cloud_mask=f"{role}/cloud_mask.png", red=f"{role}/red.tif", nir=f"{role}/nir.tif",
            green=f"{role}/green.tif", blue=f"{role}/blue.tif",
            grid=dict(crs="EPSG:32722", size=[32, 32], pixel_size_m=10,
                      transform=[10, 0, 400000, 0, -10, 9600000]),
            image=f"{role}/rgb.png", valid=f"{role}/valid.png", cloud=f"{role}/cloud.png",
            rgb=f"{role}/rgb.tif", scl=f"{role}/scl.tif", valid_fraction=1, cloud_fraction=0,
        ))
    return dict(version=1, source="Sentinel-2 L2A", case_id="TEST", frames=frames,
                alert_date=None, overlays={f["role"]: f["cloud"] for f in frames})


class ContractTests(unittest.TestCase):
    def test_valid_without_report_date(self):
        validate_case(sample())

    def test_reject_bad_metadata(self):
        for key, value in (("stac_id", "S2B_22MDB_20240702_0_L2A"), ("red", "A/red.tif"),
                           ("acquired", "2023-07-01"),
                           ("valid", "../outside"), ("cloud_fraction", 12)):
            case = sample()
            case["frames"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_case(case)

    def test_reject_wrong_grid(self):
        case = sample()
        for frame in case["frames"]:
            frame["grid"]["crs"] = "EPSG:4326"
        with self.assertRaises(ValueError):
            validate_case(case)

    def test_bad_dates_missing_fields_and_impossible_coverage(self):
        for patch in ({"valid_pixels": 9}, {"cloud_fraction": 0.01}, {"valid_fraction": True},
                      {"acquired_utc": "2025-07-01T12:00:00Z"}, {"red": "b/RED.tif"}):
            case = sample()
            case["frames"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_case(case)
        with self.assertRaises(ValueError):
            validate_case({})

    def test_index_and_coordinates(self):
        case = sample()
        case["bbox_wgs84"] = [-53, -8, -52, -7]
        refs = []
        for frame in case["frames"]:
            label = "S2A_T22MDB_" + frame["acquired"].replace("-", "") + "T135212_L2A"
            frame["index_scene_id"] = label
            refs.append(dict(role=frame["role"], acquired=frame["acquired"], stac_id=label))
        index = {"TEST": dict(case, frames=refs, latitude=-7.5, longitude=-52.5)}
        validate_case(case, index)
        index["TEST"]["longitude"] = -50
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_case(case, index)

    def test_native_catalog_ids_and_alternate_followup(self):
        case = sample()
        case["bbox_wgs84"] = [-53, -8, -52, -7]
        refs = [dict(frame) for frame in case["frames"]]
        index = {"TEST": dict(case, frames=refs, latitude=-7.5, longitude=-52.5)}
        validate_case(case, index)
        refs[2]["stac_id"] = "S2B_22MDB_20250701_0_L2A"
        with self.assertRaisesRegex(ValueError, "shared index"):
            validate_case(case, index)

    def test_detect_tampering(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from imagery.contract import verify_files
        case = sample()
        case["sha256"] = {}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for frame in case["frames"]:
                for name in frame.values():
                    if isinstance(name, str) and name.endswith((".png", ".tif")):
                        path = folder / name
                        path.parent.mkdir(exist_ok=True)
                        path.write_bytes(b"original")
                        case["sha256"][name] = hashlib.sha256(b"original").hexdigest()
            verify_files(case, folder)
            (folder / "A/red.tif").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_files(case, folder)

    def test_class_totals(self):
        case = sample()
        frame = case["frames"][0]
        frame.update(scl_counts={str(i): 1024 if i == 4 else 0 for i in range(12)},
                     valid_pixels=1024, cloud_pixels=0, vegetation_fraction=1,
                     classification="A/classes.png")
        validate_case(case)
        frame["vegetation_fraction"] = 0.9
        with self.assertRaisesRegex(ValueError, "SCL classes"):
            validate_case(case)
