import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from scripts.predict_sites import load_original, predict, run_site
from scripts.model_masks import RUN, check_run, classify, digest, model_heatmap, overlay, recount, verify_site


class MaskTests(unittest.TestCase):
    def test_threshold_inclusive_only_on_valid_pixels(self):
        valid = np.array([[True, True, False]])
        scores = np.array([[0.2, 0.3, 1.]])
        result = classify(scores, valid, 0.3)
        self.assertEqual(result.tolist(), [[False, True, False]])
        for bad in (scores.T, scores * np.nan, scores * 2):
            with self.assertRaises(ValueError):
                classify(bad, valid, 0.3)

    def test_model_heatmap_respects_the_calibrated_threshold_and_visibility(self):
        valid = np.array([[True, True, True, False]])
        heat = np.asarray(model_heatmap(np.array([[0., 0.169999, 0.17, 1.]]), valid, 0.17))
        self.assertEqual((heat[..., 3] > 0).tolist(), valid.tolist())
        self.assertEqual(heat[0, :, 1].tolist(), [220, 1, 0, 0])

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
                    model_heatmap(np.ones((2, 2)), valid, 0.17).save(folder / f"model-heat-{role}.png")
            meta = dict(version=1, frames=frames)
            entry = dict(**meta, width=2, height=2, images=hashes, counts=recount(masks),
                         heatmaps=[digest(folder / f"model-heat-{role}.png") for role in "BC"],
                         masks=[digest(folder / f"model-{role}.png") for role in "BC"])
            verify_site(folder, meta, entry)
            for patch in (dict(counts={}), dict(images=hashes[::-1] + ["bad"]),
                          dict(frames=frames[::-1]), dict(version=2), dict(masks=["bad", "bad"]), dict(heatmaps=["bad", "bad"])):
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

    def test_staged_pair_inference_excludes_obscured_dates_and_rejects_stale_images(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires optional PyTorch")

        class Probe:
            def predict_raw_score_map(self, a, b):
                assert a.max() == 0 and b.min() == 1
                return torch.tensor([[[[0.5, 0.75, 0.75]]]])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "fixture"
            folder.mkdir()
            meta = dict(version=1, frames=[])
            index = dict(case_id="fixture", frames=[], sha256={})
            for i, role in enumerate("ABC"):
                frame = dict(role=role, acquired=f"202{i}-01-01", stac_id=role)
                meta["frames"].append(frame)
                path = folder / f"{role}-{frame['acquired']}.png"
                Image.new("RGB", (3, 1), "white" if i else "black").save(path)
                valid = np.array([[i < 2, i < 2, i == 0]])
                Image.fromarray(valid).save(path.with_stem(path.stem + "-valid"))
                index["sha256"][path.name] = digest(path)
                index["frames"].append(dict(**frame, layers=dict(image=path.name),
                                            usable_fraction=float(valid.mean())))
            (folder / "previews.json").write_text(json.dumps(index), encoding="utf8")
            entry = run_site("fixture", meta, {}, Probe(), root)
            self.assertEqual(entry["counts"], dict(total=3, usable_ab=2, usable_ac=0,
                             flagged=1, changed_ac=0, visible=0, persistent=0))
            Image.new("RGB", (3, 1), "red").save(path)
            with self.assertRaisesRegex(ValueError, "Unverified RGB"):
                run_site("fixture", meta, {}, Probe(), root)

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
