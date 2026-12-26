"""Unit tests for the Forest-Change dataset loader and split-isolation checks."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from ml.dataset_loader import (
    SplitIsolationError,
    load_forest_change_manifest,
    load_group_isolated_forest_change_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_ZIP_PATH = REPO_ROOT / "datasets" / "Forest-Change" / "Forest-Change-dataset.zip"


def _write_synthetic_zip(
    zip_path: Path,
    split_specs: dict[str, list[tuple[str, bytes, bytes, bytes]]],
    *,
    include_macos_noise: bool = True,
) -> None:
    with zipfile.ZipFile(zip_path, "w") as archive:
        if include_macos_noise:
            archive.writestr("__MACOSX/._Forest-Change-dataset", b"junk")
            archive.writestr("Forest-Change-dataset/.DS_Store", b"junk")
        for split, items in split_specs.items():
            for stem, data_a, data_b, data_label in items:
                archive.writestr(f"Forest-Change-dataset/images/{split}/A/{stem}.png", data_a)
                archive.writestr(f"Forest-Change-dataset/images/{split}/B/{stem}.png", data_b)
                archive.writestr(
                    f"Forest-Change-dataset/images/{split}/label/{stem}.png", data_label
                )
                if include_macos_noise:
                    archive.writestr(
                        f"__MACOSX/Forest-Change-dataset/images/{split}/A/._{stem}.png", b"junk"
                    )


class ForestChangeDatasetLoaderTests(unittest.TestCase):
    def test_loads_zip_filters_macos_noise_and_enforces_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc.zip"
            specs = {
                "train": [("tr_1", b"a1", b"b1", b"l1"), ("tr_2", b"a2", b"b2", b"l2")],
                "val": [("va_1", b"a3", b"b3", b"l3")],
                "test": [("te_1", b"a4", b"b4", b"l4")],
            }
            _write_synthetic_zip(zip_path, specs)
            group_map = {"tr_1": "g1", "tr_2": "g1", "va_1": "g2", "te_1": "g3"}

            manifest = load_forest_change_manifest(
                zip_path,
                group_map=group_map,
                expected_counts=(2, 1, 1),
                expected_groups=3,
            )
            self.assertEqual(manifest.counts, (2, 1, 1))
            self.assertEqual(manifest.linked_groups, 3)
            self.assertTrue(manifest.isolated_from_brazil_sites)
            self.assertEqual(manifest.summary()["counts"], {"train": 2, "val": 1, "test": 1})

    def test_loads_extracted_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "Forest-Change-dataset"
            for split, stem, payload in (
                ("train", "tr_1", b"1"),
                ("val", "va_1", b"2"),
                ("test", "te_1", b"3"),
            ):
                for role in ("A", "B", "label"):
                    target = root / "images" / split / role / f"{stem}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload + role.encode("ascii"))

            manifest = load_forest_change_manifest(
                root,
                expected_counts=(1, 1, 1),
                expected_groups=None,
            )
            self.assertEqual(manifest.counts, (1, 1, 1))

    def test_rejects_linked_group_leakage_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc_leak.zip"
            specs = {
                "train": [("tr_1", b"a1", b"b1", b"l1")],
                "val": [("va_1", b"a2", b"b2", b"l2")],
                "test": [("te_1", b"a3", b"b3", b"l3")],
            }
            _write_synthetic_zip(zip_path, specs)
            group_map = {"tr_1": "g1", "va_1": "g1", "te_1": "g2"}

            with self.assertRaisesRegex(SplitIsolationError, "leaks across splits"):
                load_forest_change_manifest(
                    zip_path,
                    group_map=group_map,
                    expected_counts=(1, 1, 1),
                    expected_groups=2,
                )

    def test_rejects_duplicate_image_hash_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc_dup.zip"
            specs = {
                "train": [("tr_1", b"same-image", b"b1", b"l1")],
                "val": [("va_1", b"same-image", b"b2", b"l2")],
                "test": [("te_1", b"a3", b"b3", b"l3")],
            }
            _write_synthetic_zip(zip_path, specs)

            with self.assertRaisesRegex(SplitIsolationError, "Image hash"):
                load_forest_change_manifest(
                    zip_path,
                    expected_counts=(1, 1, 1),
                    expected_groups=None,
                )

    def test_rejects_wrong_split_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc_counts.zip"
            specs = {
                "train": [("tr_1", b"a1", b"b1", b"l1")],
                "val": [("va_1", b"a2", b"b2", b"l2")],
                "test": [],
            }
            _write_synthetic_zip(zip_path, specs)

            with self.assertRaisesRegex(SplitIsolationError, "split counts"):
                load_forest_change_manifest(zip_path)

    def test_rejects_incomplete_pair(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc_incomplete.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("Forest-Change-dataset/images/train/A/tr_1.png", b"a1")
                archive.writestr("Forest-Change-dataset/images/train/B/tr_1.png", b"b1")

            with self.assertRaisesRegex(SplitIsolationError, "Incomplete pair"):
                load_forest_change_manifest(
                    zip_path,
                    expected_counts=None,
                    expected_groups=None,
                )

    @unittest.skipUnless(REAL_ZIP_PATH.exists(), "Local Forest-Change archive not present")
    def test_local_forest_change_archive_has_expected_counts_and_zero_hash_overlap(self) -> None:
        with self.assertRaisesRegex(SplitIsolationError, "split counts"):
            load_forest_change_manifest(REAL_ZIP_PATH)

        manifest = load_forest_change_manifest(
            REAL_ZIP_PATH,
            expected_counts=(270, 31, 33),
            expected_groups=None,
            check_image_hashes=False,
        )
        self.assertEqual(manifest.counts, (270, 31, 33))
        self.assertEqual(sum(manifest.counts), 334)
        self.assertEqual(manifest.dataset_id, "Forest-Change")

        isolated = load_group_isolated_forest_change_manifest(REAL_ZIP_PATH)
        self.assertEqual(isolated.counts, (232, 49, 53))
        self.assertEqual(isolated.linked_groups, 25)
        self.assertTrue(isolated.group_map_provided)
        self.assertTrue(isolated.isolated_from_brazil_sites)

    def test_group_isolated_partitioner_keeps_shared_photographs_together(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "fc_repack.zip"
            # Two pairs share photo "shared_img" across raw train/val, plus two standalone pairs.
            specs = {
                "train": [
                    ("p1", b"shared_img", b"img_b1", b"l1"),
                    ("p2", b"img_a2", b"img_b2", b"l2"),
                ],
                "val": [
                    ("p3", b"shared_img", b"img_b3", b"l3"),
                ],
                "test": [
                    ("p4", b"img_a4", b"img_b4", b"l4"),
                ],
            }
            _write_synthetic_zip(zip_path, specs)
            isolated = load_group_isolated_forest_change_manifest(
                zip_path,
                target_counts=(2, 1, 1),
                expected_groups=3,
            )
            self.assertEqual(isolated.counts, (2, 1, 1))
            self.assertEqual(isolated.linked_groups, 3)
            # p1 and p3 share b"shared_img" so they must land in the same split (train)
            train_ids = {pair.pair_id for pair in isolated.splits["train"]}
            self.assertEqual(train_ids, {"p1", "p3"})


if __name__ == "__main__":
    unittest.main()
