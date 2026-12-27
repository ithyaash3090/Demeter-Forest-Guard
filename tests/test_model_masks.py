import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from scripts.model_masks import classify, digest, overlay, recount, verify_site


class MaskTests(unittest.TestCase):
    def test_threshold_inclusive_only_on_valid_pixels(self):
        valid = np.array([[True, True, False]])
        scores = np.array([[0.2, 0.3, 1.]])
        result = classify(scores, valid, 0.3)
        self.assertEqual(result.tolist(), [[False, True, False]])
        for bad in (scores.T, scores * np.nan, scores * 2):
            with self.assertRaises(ValueError):
                classify(bad, valid, 0.3)

    def test_c_only_and_obscured_are_not_persistent(self):
        b = overlay(np.ones((1, 4), bool), np.array([[True, True, True, False]]))
        c = overlay(np.array([[True, False, True, True]]), np.array([[True, False, False, True]]))
        self.assertEqual(recount([b, c]), dict(total=4, usable_ab=4, usable_ac=3, flagged=3,
                                              visible=2, persistent=1, changed_ac=2))
        with self.assertRaises(ValueError):
            recount([b, Image.new("RGBA", b.size, (0, 0, 0, 100))])
        with self.assertRaises(ValueError):
            recount([b, Image.new("RGBA", (2, 2))])

    def test_missing_followup_is_distinct_from_a_clear_empty_mask(self):
        valid = np.ones((1, 2), bool)
        empty = np.zeros_like(valid)
        b = overlay(valid, valid)
        self.assertEqual(recount([b, overlay(empty, empty)])["visible"], 0)
        self.assertEqual(recount([b, overlay(valid, empty)])["visible"], 2)
        self.assertEqual(recount([overlay(valid, empty), b])["flagged"], 0)
        with self.assertRaises(ValueError):
            overlay(empty, valid)

    def test_release_rejects_changed_inputs_counts_and_scene_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            valid = np.ones((2, 2), bool)
            frames, hashes, masks = [], [], []
            for i, role in enumerate("ABC"):
                date = f"202{i}-03-04"
                frames.append(dict(role=role, acquired=date, stac_id=role))
                image = folder / f"{role}-{date}.png"
                Image.new("RGB", (2, 2)).save(image)
                hashes.append(digest(image))
                if i:
                    masks.append(overlay(valid, valid))
                    masks[-1].save(folder / f"model-{role}.png")
            meta = dict(version=1, frames=frames)
            entry = dict(**meta, width=2, height=2, images=hashes, counts=recount(masks),
                         masks=[digest(folder / f"model-{role}.png") for role in "BC"])
            verify_site(folder, meta, entry)
            for patch in (dict(counts={}), dict(images=hashes[::-1] + ["bad"]),
                          dict(frames=frames[::-1]), dict(version=2), dict(masks=["bad", "bad"])):
                with self.assertRaises(ValueError):
                    verify_site(folder, meta, entry | patch)
            Image.new("RGB", (2, 2), "white").save(image)
            with self.assertRaises(ValueError):
                verify_site(folder, meta, entry)
