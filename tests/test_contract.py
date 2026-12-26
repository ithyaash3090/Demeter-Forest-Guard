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
