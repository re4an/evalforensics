import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalforensics.contamination import audit_contamination, ngrams  # noqa: E402
from evalforensics.judge import (  # noqa: E402
    audit_judge_vs_human, cohens_kappa, fleiss_kappa,
    krippendorff_alpha_nominal, position_bias, rogan_gladen_correction,
    self_preference, verbosity_bias,
)
from evalforensics.preference import (  # noqa: E402
    PreferencePair, audit_preferences, count_3_cycles, jaccard, tokenize,
)


class TestAgreement(unittest.TestCase):
    def test_cohens_kappa_known_value(self):
        a = [1, 1, 1, 0, 0, 0, 1, 0]
        b = [1, 1, 0, 0, 0, 1, 1, 0]
        self.assertAlmostEqual(cohens_kappa(a, b), 0.5, places=10)

    def test_kappa_perfect_agreement(self):
        self.assertEqual(cohens_kappa([1, 0, 1], [1, 0, 1]), 1.0)

    def test_fleiss_kappa_known_value(self):
        ratings = [[1, 1, 1], [0, 0, 0], [1, 1, 0], [0, 0, 1]]
        self.assertAlmostEqual(fleiss_kappa(ratings), 1 / 3, places=10)

    def test_fleiss_requires_fixed_raters(self):
        with self.assertRaises(ValueError):
            fleiss_kappa([[1, 1], [0, 0, 0]])

    def test_krippendorff_perfect(self):
        self.assertEqual(krippendorff_alpha_nominal([[1, 1], [0, 0], [1, 1]]), 1.0)

    def test_krippendorff_known_value_with_missing(self):
        alpha = krippendorff_alpha_nominal([[1, 1], [0, 0], [1, 0], [0, 1]])
        self.assertAlmostEqual(alpha, 0.125, places=10)
        alpha_missing = krippendorff_alpha_nominal([[1, 1], [0, None], [0, 0]])
        self.assertEqual(alpha_missing, 1.0)


class TestJudgeAudit(unittest.TestCase):
    def test_sensitivity_specificity(self):
        human = ["pass"] * 10 + ["fail"] * 10
        judge = ["pass"] * 8 + ["fail"] * 2 + ["fail"] * 7 + ["pass"] * 3
        audit = audit_judge_vs_human(human, judge, positive_label="pass")
        self.assertAlmostEqual(audit.sensitivity, 0.8)
        self.assertAlmostEqual(audit.specificity, 0.7)
        self.assertAlmostEqual(audit.agreement, 0.75)

    def test_rogan_gladen(self):
        # apparent 0.5, sens 0.9, spec 0.8 -> (0.5+0.8-1)/0.7
        self.assertAlmostEqual(rogan_gladen_correction(0.5, 0.9, 0.8), 0.3 / 0.7)
        with self.assertRaises(ValueError):
            rogan_gladen_correction(0.5, 0.5, 0.5)

    def test_position_bias_consistent_judge(self):
        original = ["A", "B", "A", "B"]
        swapped = ["B", "A", "B", "A"]  # picks same response after swap
        result = position_bias(original, swapped)
        self.assertEqual(result.flip_rate, 0.0)
        self.assertEqual(result.first_position_win_rate, 0.5)

    def test_position_bias_always_first(self):
        result = position_bias(["A"] * 10, ["A"] * 10)
        self.assertEqual(result.flip_rate, 1.0)
        self.assertEqual(result.first_position_win_rate, 1.0)
        self.assertTrue(result.findings)

    def test_verbosity_bias(self):
        result = verbosity_bias(
            [300, 200, 100, 400], [100, 100, 300, 100],
            [True, True, False, True],
        )
        self.assertEqual(result.longer_wins_rate, 1.0)
        self.assertGreater(result.correlation, 0.5)

    def test_self_preference(self):
        result = self_preference(
            "model_x", ["model_x"] * 10 + ["model_y"] * 10,
            [True] * 9 + [False] + [True] * 5 + [False] * 5,
        )
        self.assertAlmostEqual(result.own_win_rate, 0.9)
        self.assertTrue(result.findings)


class TestPreference(unittest.TestCase):
    def test_tokenize_and_jaccard(self):
        self.assertEqual(tokenize("Hello, World! 42"), ["hello", "world", "42"])
        self.assertEqual(jaccard({"a", "b"}, {"b", "c"}), 1 / 3)
        self.assertEqual(jaccard(set(), set()), 1.0)

    def test_count_3_cycles(self):
        self.assertEqual(count_3_cycles([("a", "b"), ("b", "c"), ("c", "a")]), 1)
        self.assertEqual(count_3_cycles([("a", "b"), ("b", "c"), ("a", "c")]), 0)

    def test_length_bias_detected(self):
        pairs = [
            PreferencePair(f"prompt {i}", "a much longer chosen answer here", "short")
            for i in range(20)
        ]
        audit = audit_preferences(pairs)
        self.assertEqual(audit.chosen_longer_rate, 1.0)
        self.assertTrue(any("longer" in f for f in audit.findings))

    def test_duplicates_and_position(self):
        pair = PreferencePair("p", "chosen text", "rejected text", chosen_position="A")
        audit = audit_preferences([pair, pair, pair])
        self.assertEqual(audit.exact_duplicate_pairs, 2)
        self.assertEqual(audit.chosen_position_a_rate, 1.0)

    def test_empty_pairs_rejected(self):
        with self.assertRaises(ValueError):
            audit_preferences([])


class TestContamination(unittest.TestCase):
    def test_ngrams(self):
        self.assertEqual(ngrams(["a", "b", "c"], 2), {("a", "b"), ("b", "c")})
        self.assertEqual(ngrams(["a"], 8), {("a",)})

    def test_exact_and_near_leaks_flagged(self):
        test = [
            "the quick brown fox jumps over the lazy dog near the river bank today",
            "a completely different question about medieval history and trade guilds",
            "the quick brown fox jumps over the lazy dog near the river bank tomorrow",
        ]
        corpus = [test[0], "unrelated document about cooking recipes and kitchen tools"]
        audit = audit_contamination(test, corpus, ngram_size=4)
        self.assertAlmostEqual(audit.exact_match_rate, 1 / 3)
        self.assertTrue(audit.items[0].flagged)
        self.assertTrue(audit.items[2].flagged)
        self.assertFalse(audit.items[1].flagged)

    def test_clean_corpus_no_flags(self):
        audit = audit_contamination(
            ["what is the capital of france and why"],
            ["a document about ocean tides and lunar cycles"],
        )
        self.assertEqual(audit.flagged_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
