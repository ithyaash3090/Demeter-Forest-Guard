import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from imagery.extended_sites import EXTRA, build, check_primary, comparison, series
from imagery.phase3 import SITES


def primary():
    result = {}
    for name in SITES:
        frames = []
        hold = name == "para_hotspot_xingu"
        for role in "ABC":
            layers = ["cloud"]
            if role == "B" or role == "C" and not hold:
                layers.extend(["outline", "heatmap"])
            frames.append(dict(role=role, offset_row_col=[0, 0], overlays=layers))
        result[name] = dict(frames=frames, followup=dict(
            state="needs_clearer_imagery" if hold else "open_review", visible=0))
    return result


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.site = dict(site_id=next(iter(EXTRA)), observations={
            key: dict(datetime=f"2026-10-0{i}T12:00:00Z", stac_id=f"S2A_21MWU_2026100{i}_0_L2A")
            for i, key in enumerate(("A_before", "B_alert", "C_clear"), 1)
        })

    def test_require_five_before_reading_optional_sources(self):
        results = primary()
        check_primary(results)
        results.pop("BR012")
        with TemporaryDirectory() as tmp, patch("imagery.extended_sites.replay", return_value=results):
            output = Path(tmp) / "new"
            with self.assertRaisesRegex(ValueError, "Five"):
                build(Path(tmp), Path(tmp), output)
            self.assertFalse(output.exists())

    def test_reject_shift_missing_layer_or_unsupported_xingu_comparison(self):
        for site, frame, key, value in (
            ("BR051", 0, "offset_row_col", [0, 1]),
            ("BR021", 1, "overlays", ["cloud", "outline"]),
            ("para_hotspot_xingu", 2, "overlays", ["cloud", "heatmap", "outline"]),
        ):
            results = primary()
            results[site]["frames"][frame][key] = value
            with self.assertRaisesRegex(ValueError, "layer"):
                check_primary(results)
        results = primary()
        results["para_hotspot_xingu"]["followup"]["visible"] = 1
        with self.assertRaisesRegex(ValueError, "Xingu"):
            check_primary(results)

    def test_preserve_existing_output(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "new output"):
                build(Path(tmp), Path(tmp), Path(tmp))

    def test_no_cloudy_substitution_or_repeated_dates(self):
        obs = self.site["observations"]
        obs["C_cloudy"] = obs.pop("C_clear")
        with self.assertRaisesRegex(ValueError, "Missing"):
            series(self.site)
        obs["C_clear"] = deepcopy(obs["B_alert"])
        with self.assertRaisesRegex(ValueError, "sequence"):
            series(self.site)

    def test_offline_controls_follow_only_available_layers(self):
        index = series(self.site)
        for frame in index["frames"]:
            frame.update(layers=dict(image="rgb.png", cloud="mask.png"), usable_fraction=1, cloud_fraction=0)
        index["frames"][2]["followup"] = dict(flagged=0, visible=0, persistent=0, state="open_review")
        html = comparison(index["case_id"], index)
        self.assertEqual(html.count('type="checkbox"'), 3)
        self.assertNotIn('class="heatmap"', html)
        self.assertIn("open review", html)
        self.assertNotIn("https://", html)
