import unittest
from unittest.mock import patch

from ml import siamese_unet as net


class GroupSelectionTests(unittest.TestCase):
    def setUp(self):
        self.groups = {
            str(i): net.GroupHistogram(positive=[0, 1, 0], negative=[1, 0, 0], pairs=1)
            for i in range(5)
        }

    def test_holdout_cannot_change_its_own_threshold(self):
        first = net.score_validation_groups(self.groups, [0.3, 0.7])
        self.groups["0"] = net.GroupHistogram(
            positive=[0, 0, 100], negative=[0, 100, 0], pairs=1
        )
        second = net.score_validation_groups(self.groups, [0.3, 0.7])
        self.assertEqual(first.folds[0].raw_threshold, 0.3)
        self.assertEqual(second.folds[0].raw_threshold, 0.3)
        self.assertEqual(second.folds[1].raw_threshold, 0.7)
        self.assertEqual(second.pooled_oof.tp, 100)
        self.assertEqual(second.worst_f1, 0)

    def test_requires_five_groups(self):
        self.groups.pop("4")
        with self.assertRaisesRegex(ValueError, "five"):
            net.score_validation_groups(self.groups, [0.3, 0.7])

    def test_empty_positives_and_ties_retain_first_pooled_epoch(self):
        for hist in self.groups.values():
            hist.positive = [0] * 101
            hist.negative = [1] + [0] * 100
        scores = net.score_validation_groups(self.groups, net.RAW_GRID)
        self.assertEqual(scores.rank(), (0, 0, 0))
        self.assertTrue(all(f.raw_threshold == 1 for f in scores.folds))
        history = [
            net.EpochMetrics(
                epoch=i,
                train_loss=0,
                val_loss=0,
                val_metrics=scores.pooled_oof,
                group_validation=scores,
            )
            for i in (1, 2)
        ]
        comparison = net.compare_selectors(history, 0.5)
        self.assertEqual(comparison.selected, "pooled")
        self.assertEqual(comparison.candidate_epoch, 1)
        self.assertEqual(comparison.baseline_epoch, 1)

    def test_validation_only_blocks_held_out_benchmark_before_loading(self):
        from ml.evaluation import evaluate_forest_change_benchmark

        with self.assertRaisesRegex(ValueError, "Held-out evaluation disabled"):
            evaluate_forest_change_benchmark(
                train_config=net.TrainingConfig(validation_only=True)
            )

    def test_worst_group_then_lower_mean_fpr_break_ties(self):
        scores = net.score_validation_groups(self.groups, [0.3, 0.7])
        worse_min = scores.model_copy(update={"worst_f1": 0.2})
        higher_fpr = scores.model_copy(update={"mean_fpr": 0.1})
        self.assertGreater(higher_fpr.rank(), worse_min.rank())
        self.assertGreater(scores.rank(), higher_fpr.rank())

    @unittest.skipUnless(net.TORCH_AVAILABLE, "needs torch")
    def test_inclusive_histogram_edges_and_repeated_groups(self):
        torch = net.torch
        cache = {}
        net._cache_batch(
            cache,
            {"group_id": ["a", "a"]},
            torch.tensor([[0.0, 0.5], [0.5, 1.0]]),
            torch.tensor([[False, True], [False, True]]),
            [0.5, 1.0],
        )
        self.assertEqual(cache["a"].pairs, 2)
        self.assertEqual(cache["a"].metrics(0), net.metrics_from_counts(2, 1, 1, 0))
        self.assertEqual(cache["a"].metrics(1), net.metrics_from_counts(1, 0, 2, 1))

    @unittest.skipUnless(
        net.TORCH_AVAILABLE and net.TORCHVISION_AVAILABLE, "needs torch"
    )
    def test_validation_only_and_distinct_winners(self):
        torch = net.torch

        class Tiny(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.epoch = torch.nn.Parameter(torch.zeros(()))

            def forward(self, before, after):
                return before if self.epoch.item() == 1 else after

        def train(model, *args):
            with torch.no_grad():
                model.epoch.add_(1)
            return 0

        # First epoch finds positives in only one group.
        # Second epoch separates all pixels below the fixed cutoff.
        batch = {
            "before": torch.tensor([[3.0, -3.0]] + [[-3.0, -3.0]] * 4).view(5, 1, 1, 2),
            "after": torch.tensor([[-1.0, -3.0]] * 5).view(5, 1, 1, 2),
            "mask": torch.tensor([[1.0, 0.0]] * 5).view(5, 1, 1, 2),
            "group_id": list("abcde"),
        }
        with (
            patch.object(net, "SiameseUNetResNet34", Tiny),
            patch.object(net, "train_one_epoch", train),
        ):
            result = net.run_training_pipeline(
                [],
                [batch],
                test_loader=object(),
                train_config=net.TrainingConfig(
                    device="cpu", epochs=2, selector="group_oof", validation_only=True
                ),
            )
        self.assertIsNone(result.eval_metrics)
        self.assertEqual(result.comparison.baseline_epoch, 1)
        self.assertEqual(result.best_epoch, 2)
        self.assertEqual(result.threshold_selected_on, "validation_only")
        self.assertEqual(result.decision_threshold, 0.26)
        self.assertFalse(result.confidence_available)
