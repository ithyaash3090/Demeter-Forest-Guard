"""Unit tests for ml/site_consistency.py."""

import json
import unittest
import numpy as np

from ml.site_consistency import (
    NON_EXTRAPOLATION_DISCLAIMER,
    SiteConsistencyInput,
    analyze_expanded_sites,
    analyze_site_consistency,
    format_consistency_markdown,
    is_brazilian_region,
)


class TestSiteConsistency(unittest.TestCase):
    def test_is_brazilian_region(self) -> None:
        self.assertTrue(is_brazilian_region("brazil_amazon_north"))
        self.assertTrue(is_brazilian_region("Cerrado-West"))
        self.assertTrue(is_brazilian_region("Mato Grosso"))
        self.assertFalse(is_brazilian_region("forest_change_test"))

    def test_unlabelled_brazilian_site_blocks_accuracy_claims(self) -> None:
        report = analyze_site_consistency(
            SiteConsistencyInput(
                site_id="br-para-01",
                region="brazil_amazon",
                has_ground_truth_labels=False,
                siamese_scores=np.array([[0.1, 0.8], [0.6, 0.2]]),
                rgb_diff_scores=np.array([[0.2, 0.7], [0.4, 0.3]]),
                siamese_confidence_available=True,
                rgb_diff_confidence_available=False,
                threshold=0.5,
            )
        )
        self.assertTrue(report.is_brazilian_site)
        self.assertFalse(report.calibrated_accuracy_claim_allowed)
        self.assertEqual(report.calibrated_accuracy_status, "disallowed_unlabelled_brazilian_site")
        self.assertTrue(report.siamese_confidence_available)
        self.assertFalse(report.rgb_diff_confidence_available)
        self.assertEqual(report.disclaimer, NON_EXTRAPOLATION_DISCLAIMER)
        # Pixels: (0.1<0.5, 0.2<0.5) agree; (0.8>=0.5, 0.7>=0.5) agree;
        # (0.6>=0.5, 0.4<0.5) disagree; (0.2<0.5, 0.3<0.5) agree => 3/4 = 0.75
        self.assertAlmostEqual(report.agreement.binary_agreement_rate, 0.75)
        self.assertAlmostEqual(report.agreement.disagreement_rate, 0.25)
        self.assertAlmostEqual(report.agreement.positive_agreement_rate, 0.25)
        self.assertAlmostEqual(report.agreement.mean_abs_score_diff, 0.125)

    def test_labelled_site_allows_accuracy_claim_flag(self) -> None:
        report = analyze_site_consistency(
            SiteConsistencyInput(
                site_id="fc-test-01",
                region="forest_change",
                has_ground_truth_labels=True,
                siamese_scores=np.array([0.9, 0.9, 0.1, 0.1]),
                rgb_diff_scores=np.array([0.9, 0.9, 0.1, 0.1]),
                siamese_confidence_available=True,
                rgb_diff_confidence_available=True,
            )
        )
        self.assertFalse(report.is_brazilian_site)
        self.assertTrue(report.calibrated_accuracy_claim_allowed)
        self.assertEqual(report.calibrated_accuracy_status, "allowed_labelled_site")
        self.assertAlmostEqual(report.agreement.binary_agreement_rate, 1.0)
        self.assertAlmostEqual(report.agreement.pearson_correlation or 0.0, 1.0)

    def test_zero_variance_correlation_is_none(self) -> None:
        report = analyze_site_consistency(
            SiteConsistencyInput(
                site_id="br-flat-01",
                region="brazil_cerrado",
                has_ground_truth_labels=False,
                siamese_scores=np.full((2, 2), 0.2),
                rgb_diff_scores=np.array([[0.1, 0.2], [0.3, 0.4]]),
            )
        )
        self.assertIsNone(report.agreement.pearson_correlation)

    def test_expanded_sites_summary_and_markdown(self) -> None:
        summary = analyze_expanded_sites(
            [
                SiteConsistencyInput(
                    site_id="br-01",
                    region="brazil_amazon",
                    has_ground_truth_labels=False,
                    siamese_scores=np.array([0.8, 0.2]),
                    rgb_diff_scores=np.array([0.7, 0.3]),
                    siamese_confidence_available=True,
                    rgb_diff_confidence_available=False,
                ),
                SiteConsistencyInput(
                    site_id="br-02",
                    region="brazil_cerrado",
                    has_ground_truth_labels=False,
                    siamese_scores=np.array([0.6, 0.4]),
                    rgb_diff_scores=np.array([0.4, 0.6]),
                    siamese_confidence_available=False,
                    rgb_diff_confidence_available=False,
                ),
            ]
        )
        self.assertEqual(summary.site_count, 2)
        self.assertEqual(summary.unlabelled_brazilian_site_count, 2)
        self.assertEqual(summary.calibrated_accuracy_claims_emitted, 0)
        self.assertAlmostEqual(summary.mean_binary_agreement_rate, 0.5)
        serialized = json.dumps(summary.to_dict())
        self.assertIn("disallowed_unlabelled_brazilian_site", serialized)

        md = format_consistency_markdown(summary)
        self.assertIn("Expanded-Site Consistency Report", md)
        self.assertIn("br-01", md)
        self.assertIn("disallowed_unlabelled_brazilian_site", md)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            analyze_expanded_sites([])
        with self.assertRaises(ValueError):
            analyze_site_consistency(
                SiteConsistencyInput(
                    site_id="bad-shape",
                    region="brazil",
                    has_ground_truth_labels=False,
                    siamese_scores=np.array([0.1, 0.2]),
                    rgb_diff_scores=np.array([0.1]),
                )
            )
        with self.assertRaises(ValueError):
            analyze_site_consistency(
                SiteConsistencyInput(
                    site_id="bad-nan",
                    region="brazil",
                    has_ground_truth_labels=False,
                    siamese_scores=np.array([np.nan, 0.2]),
                    rgb_diff_scores=np.array([0.1, 0.2]),
                )
            )


if __name__ == "__main__":
    unittest.main()
