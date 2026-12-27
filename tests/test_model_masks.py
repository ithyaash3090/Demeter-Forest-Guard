import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from scripts.predict_sites import load_original, predict
from scripts.model_masks import RUN, check_run, classify, digest, overlay, recount, screening, verify_site


class MaskTests(unittest.TestCase):
    def test_heatmap_preserves_mask_and_supplies_only_measured_priority_inputs(self):
        valid = np.ones((1, 10), bool)
        scores = np.array([[0.4, 0.8] * 5])
        b = overlay(valid, classify(scores, valid, 0.3), scores)
        self.assertEqual(b.getpixel((0, 0)), (255, 153, 0, 195))
        self.assertEqual(b.getpixel((1, 0)), (255, 51, 0, 195))
        c = overlay(valid, classify(scores, valid, 0.7), scores)
        result = screening([b, c])
        self.assertAlmostEqual(result["mean_flag_score"], 0.6)
        # 18 for strength + 15 for persistence + 0.4 for area, out of 80.
        self.assertEqual(result["priority"], 41.8)
        self.assertEqual(result["missing_inputs"], ["repeat_alert_dates", "protected_area"])
        self.assertEqual(recount([b, c])["persistent"], 5)

    def test_screening_holds_cloudy_followup_and_never_ranks_empty_masks(self):
        valid = np.ones((1, 10), bool)
        b = overlay(valid, valid)
        for usable, state in [(7, "ranked"), (6, "needs_clearer_imagery"), (0, "needs_clearer_imagery")]:
            visible = np.arange(10)[None, :] < usable
            result = screening([b, overlay(visible, visible)])
            self.assertEqual(result["queue"], state)
            self.assertEqual(result["priority"] is None, usable < 7)
        empty = screening([overlay(valid, ~valid), b])
        self.assertEqual(empty["queue"], "open_review")
        self.assertIsNone(empty["priority"])
        self.assertIsNone(empty["mean_flag_score"])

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
            entry = dict(**meta, width=2, height=2, images=hashes, counts=recount(masks), screening=screening(masks),
                         masks=[digest(folder / f"model-{role}.png") for role in "BC"])
            verify_site(folder, meta, entry)
            for patch in (dict(counts={}), dict(screening={"priority": 100}), dict(pixel_area_m2=1),
                          dict(images=hashes[::-1] + ["bad"]),
                          dict(frames=frames[::-1]), dict(version=2), dict(masks=["bad", "bad"])):
                with self.assertRaises(ValueError):
                    verify_site(folder, meta, entry | patch)
            Image.new("RGB", (2, 2), "white").save(image)
            with self.assertRaises(ValueError):
                verify_site(folder, meta, entry)

    def test_original_checkpoint_required_before_deserialization(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "siamese_p3t4.pt"
            with self.assertRaises(FileNotFoundError):
                load_original(path)
            path.write_bytes(b"invalid checkpoint")
            with self.assertRaisesRegex(ValueError, "original"):
                load_original(path)

    def test_release_requires_original_weights_and_fit(self):
        index = dict(RUN, sites={"BR021": {}})
        check_run(index, index["sites"])
        for patch in (dict(model_sha256="a"*64), dict(model="forest-change-multiscale-v1"),
                      dict(threshold=0.3), dict(threshold_on_calibrated=False), dict(calibration={})):
            with self.assertRaises(ValueError):
                check_run(index | patch, index["sites"])

    def test_site_calibration_matches_frozen_platt_fit(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires optional PyTorch")

        class Probe:
            def predict_raw_score_map(self, a, b):
                assert a.shape == (1, 3, 1, 2) and a.dtype == torch.float32
                assert a.max() == 0 and b.min() == 1 and torch.is_inference_mode_enabled()
                return torch.tensor([[[[0.5, 0.75]]]])

        image = np.zeros((1, 2, 3), dtype=np.uint8)
        scores = predict(Probe(), image, image + 255)
        expected = 1 / (1 + np.exp(2.03008842 - 1.41083708 * np.log([1, 3])))
        np.testing.assert_allclose(scores[0], expected)
        self.assertEqual(classify(scores, np.ones_like(scores, bool), 0.17).tolist(), [[False, True]])
