"""Check both recorded validation runs even in CI without PyTorch."""

import json
import unittest
from pathlib import Path


class ValidationEvidenceTests(unittest.TestCase):
    def test_matched_runs_and_winning_epochs(self):
        folder = Path(__file__).resolve().parents[1] / "ml"
        release = json.loads((folder / "forest_change_v1.json").read_text())
        recipes = []
        for name, loss in (
            ("rare_change", "batch_dice"),
            ("focal_tversky", "focal_tversky"),
        ):
            run = json.loads((folder / f"{name}_validation.json").read_text())
            recipe = run["recipe"]
            self.assertEqual(recipe.pop("loss"), loss)
            recipes.append(recipe)
            self.assertEqual(recipe["archive_sha256"], release["archive_sha256"])
            self.assertRegex(run["selected_checkpoint_sha256"], "^[a-f0-9]{64}$")
            rows = run["history"]
            self.assertEqual([r["epoch"] for r in rows], list(range(1, 19)))
            self.assertEqual(len(rows), recipe["epochs"])
            for row in rows:
                counts = row["pooled"]
                self.assertEqual(counts["tp"] + counts["fn"], 275020)
                self.assertEqual(counts["tn"] + counts["fp"], 49 * 480 * 480 - 275020)
                self.assertAlmostEqual(
                    counts["f1"],
                    2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"]),
                    delta=0.00000051,
                )
            winner = max(
                rows,
                key=lambda row: (
                    row["pooled"]["f1"],
                    row["pooled"]["iou"],
                    row["grid_average_precision"],
                    -row["pooled"]["false_positive_rate"],
                ),
            )
            self.assertEqual(winner["epoch"], run["best_epoch"])
            groups = run["selected_groups"]
            self.assertEqual(len(groups), 5)
            for key in ("tp", "fp", "tn", "fn"):
                self.assertEqual(
                    sum(g[key] for g in groups.values()), winner["pooled"][key]
                )
        self.assertEqual(*recipes)
