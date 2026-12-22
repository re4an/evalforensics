import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalforensics.stats import (  # noqa: E402
    achieved_power, brier_score, clopper_pearson_interval, cohens_h,
    expected_calibration_error, holm_bonferroni, mcnemar_exact,
    minimum_detectable_effect, newcombe_interval, paired_bootstrap_ci,
    paired_permutation_test, pass_at_k, pass_pow_k, pearson_correlation,
    regularized_incomplete_beta, sample_size_two_proportions, wilson_interval,
)


class TestIntervals(unittest.TestCase):
    def test_wilson_known_value(self):
        iv = wilson_interval(40, 50)
        self.assertAlmostEqual(iv.low, 0.6696, places=3)
        self.assertAlmostEqual(iv.high, 0.8876, places=3)
        self.assertEqual(iv.point, 0.8)

    def test_wilson_extremes_stay_in_unit_interval(self):
        self.assertGreaterEqual(wilson_interval(0, 10).low, 0.0)
        self.assertLessEqual(wilson_interval(10, 10).high, 1.0)

    def test_clopper_pearson_known_value(self):
        # R binom.test(40, 50): 95% CI [0.6628, 0.8997]
        iv = clopper_pearson_interval(40, 50)
        self.assertAlmostEqual(iv.low, 0.6628, places=3)
        self.assertAlmostEqual(iv.high, 0.8997, places=3)

    def test_clopper_pearson_zero_successes(self):
        iv = clopper_pearson_interval(0, 10)
        self.assertEqual(iv.low, 0.0)
        self.assertAlmostEqual(iv.high, 0.3085, places=3)

    def test_clopper_pearson_wider_than_wilson(self):
        cp = clopper_pearson_interval(40, 50)
        wi = wilson_interval(40, 50)
        self.assertGreater(cp.width, wi.width)

    def test_incomplete_beta_symmetry(self):
        self.assertAlmostEqual(regularized_incomplete_beta(0.5, 2, 2), 0.5, places=10)
        self.assertAlmostEqual(
            regularized_incomplete_beta(0.3, 2, 5)
            + regularized_incomplete_beta(0.7, 5, 2), 1.0, places=10)

    def test_newcombe_known_value(self):
        iv = newcombe_interval(40, 50, 30, 50)
        self.assertAlmostEqual(iv.point, 0.2, places=10)
        self.assertAlmostEqual(iv.low, 0.0201, places=3)
        self.assertAlmostEqual(iv.high, 0.3636, places=3)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            wilson_interval(11, 10)
        with self.assertRaises(ValueError):
            clopper_pearson_interval(1, 0)


class TestPairedTests(unittest.TestCase):
    def test_mcnemar_known_value(self):
        a = [1] * 18 + [0] * 12 + [1] * 50 + [0] * 20
        b = [0] * 18 + [1] * 12 + [1] * 50 + [0] * 20
        result = mcnemar_exact(a, b)
        self.assertEqual((result.b, result.c), (18, 12))
        self.assertAlmostEqual(result.p_value, 0.3616, places=3)

    def test_mcnemar_no_discordant_pairs(self):
        self.assertEqual(mcnemar_exact([1, 0], [1, 0]).p_value, 1.0)

    def test_mcnemar_strong_effect(self):
        a = [1] * 40 + [0] * 2
        b = [0] * 40 + [1] * 2
        self.assertLess(mcnemar_exact(a, b).p_value, 0.001)

    def test_bootstrap_deterministic_and_centred(self):
        a = [1, 0, 1, 1, 0, 1] * 20
        b = [0, 0, 1, 0, 0, 1] * 20
        first = paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
        second = paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
        self.assertEqual(first, second)
        self.assertLess(first.low, first.point)
        self.assertGreater(first.high, first.point)

    def test_permutation_identical_samples(self):
        self.assertEqual(paired_permutation_test([1, 2, 3], [1, 2, 3], n_permutations=500), 1.0)

    def test_permutation_strong_effect(self):
        a = [10.0] * 30
        b = [0.0] * 30
        self.assertLess(paired_permutation_test(a, b, n_permutations=2000), 0.01)


class TestMultipleComparisonsAndEffectSizes(unittest.TestCase):
    def test_holm_known_value(self):
        self.assertEqual(
            [round(p, 4) for p in holm_bonferroni([0.01, 0.04, 0.03])],
            [0.03, 0.06, 0.06],
        )

    def test_holm_never_shrinks_p(self):
        raw = [0.2, 0.001, 0.5]
        for adjusted, original in zip(holm_bonferroni(raw), raw):
            self.assertGreaterEqual(adjusted, original)

    def test_cohens_h(self):
        self.assertAlmostEqual(cohens_h(0.83, 0.80), 0.0773, places=3)
        self.assertEqual(cohens_h(0.5, 0.5), 0.0)


class TestPower(unittest.TestCase):
    def test_sample_size_known_value(self):
        self.assertEqual(sample_size_two_proportions(0.80, 0.03), 2629)

    def test_larger_effect_needs_fewer_items(self):
        self.assertLess(
            sample_size_two_proportions(0.8, 0.10),
            sample_size_two_proportions(0.8, 0.03),
        )

    def test_mde_at_n200(self):
        self.assertAlmostEqual(minimum_detectable_effect(0.80, 200), 0.10, places=2)

    def test_power_low_for_small_effect(self):
        self.assertLess(achieved_power(0.80, 0.03, 200), 0.2)
        self.assertGreater(achieved_power(0.80, 0.03, 2629), 0.75)


class TestPassAtK(unittest.TestCase):
    def test_pass_at_k_unbiased_estimator(self):
        # 1 - C(7,2)/C(10,2) = 1 - 21/45
        self.assertAlmostEqual(pass_at_k(10, 3, 2), 1 - 21 / 45, places=10)

    def test_pass_pow_k(self):
        # C(3,2)/C(10,2) = 3/45
        self.assertAlmostEqual(pass_pow_k(10, 3, 2), 3 / 45, places=10)

    def test_pass_at_k_edges(self):
        self.assertEqual(pass_at_k(10, 10, 5), 1.0)
        self.assertEqual(pass_at_k(10, 0, 5), 0.0)
        self.assertEqual(pass_pow_k(10, 2, 5), 0.0)


class TestCalibration(unittest.TestCase):
    def test_brier_perfect_and_worst(self):
        self.assertEqual(brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertEqual(brier_score([0.0, 1.0], [1, 0]), 1.0)

    def test_ece_perfect_calibration(self):
        ece, _ = expected_calibration_error([0.5, 0.5], [1, 0], n_bins=10)
        self.assertAlmostEqual(ece, 0.0, places=10)

    def test_ece_overconfident(self):
        ece, bins = expected_calibration_error([0.99] * 10, [1] * 5 + [0] * 5)
        self.assertAlmostEqual(ece, 0.49, places=2)
        self.assertEqual(bins[-1].count, 10)

    def test_pearson(self):
        self.assertAlmostEqual(pearson_correlation([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(pearson_correlation([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertTrue(math.isfinite(pearson_correlation([1, 1, 1], [1, 2, 3])))


if __name__ == "__main__":
    unittest.main()
