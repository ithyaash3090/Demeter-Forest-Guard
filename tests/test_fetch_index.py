import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from imagery.align import align
from imagery.fetch_index import match_scene


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.frame = {"acquired": "2023-07-12", "stac_id": "S2B_T20LLQ_20230712T143817_L2A"}
        self.scene = {"id": "S2B_20LLQ_20230712_0_L2A",
                      "properties": {"datetime": "2023-07-12T14:45:29.574000Z"}}

    def test_unique_catalog_match(self):
        self.assertEqual(match_scene(self.frame, [self.scene]), self.scene)

    def test_no_nearest_day_or_ambiguous_fallback(self):
        for candidates in ([], [self.scene, self.scene],
                           [dict(self.scene, id="S2A_20LLQ_20230712_0_L2A")],
                           [dict(self.scene, id="S2B_20LLR_20230712_0_L2A")],
                           [dict(self.scene, properties={"datetime": "2023-07-13"})]):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                match_scene(self.frame, candidates)

    def test_wrong_index_date(self):
        with self.assertRaises(ValueError):
            match_scene(dict(self.frame, acquired="2024-07-12"), [self.scene])

    def test_incomplete_or_ambiguous_site(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            site = dict(site_id="BR051", observations=dict(A_before={}, B_alert={}))
            for count, error in [(1, "Missing C_clear"), (2, "Duplicate")]:
                (root / "manifest.json").write_text(json.dumps(dict(sites=[site] * count)))
                with self.assertRaisesRegex(ValueError, error):
                    align("BR051", root, root / "out")
