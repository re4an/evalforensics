import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalforensics.cli import main  # noqa: E402
from evalforensics.io import SchemaError, as_binary, load_rows, require_columns  # noqa: E402
from evalforensics.report import audit_comparison, comparison_report, render_report  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TestVerdictEngine(unittest.TestCase):
    def test_underpowered_three_point_win_is_inconclusive(self):
        # Planted demo: A 83% vs B 80%, n=200, 18 vs 12 discordant.
        a = [1] * 148 + [1] * 18 + [0] * 12 + [0] * 22
        b = [1] * 148 + [0] * 18 + [1] * 12 + [0] * 22
        audit = audit_comparison(a, b)
        self.assertEqual(audit.verdict, "INCONCLUSIVE (underpowered)")
        self.assertEqual(audit.sample_size_needed, 2629)
        self.assertTrue(audit.difference_ci.includes_zero)

    def test_large_clear_win_is_supported(self):
        a = [1] * 900 + [0] * 100
        b = [1] * 700 + [0] * 300
        # Pair them so discordant pairs strongly favour A.
        a = [1] * 700 + [1] * 200 + [0] * 100
        b = [1] * 700 + [0] * 200 + [0] * 100
        audit = audit_comparison(a, b)
        self.assertEqual(audit.verdict, "SUPPORTED")
        self.assertLess(audit.p_value, 0.05)

    def test_slice_flip_flagged(self):
        a = [1] * 90 + [0] * 10 + [1] * 76 + [0] * 24
        b = [1] * 82 + [0] * 18 + [1] * 78 + [0] * 22
        slices = ["easy"] * 100 + ["hard"] * 100
        audit = audit_comparison(a, b, slices=slices)
        self.assertEqual(len(audit.slices), 2)
        self.assertTrue(any("flips the winner" in f for f in audit.findings))

    def test_continuous_scores_use_permutation(self):
        audit = audit_comparison([0.9] * 50, [0.5] * 50)
        self.assertFalse(audit.binary)
        self.assertEqual(audit.verdict, "SUPPORTED")


class TestIO(unittest.TestCase):
    def test_load_csv_and_jsonl(self):
        rows = load_rows(EXAMPLES / "compare.csv")
        self.assertEqual(len(rows), 200)
        rows = load_rows(EXAMPLES / "preference.jsonl")
        self.assertGreater(len(rows), 70)

    def test_missing_column_error_is_friendly(self):
        with self.assertRaises(SchemaError) as ctx:
            require_columns([{"a": 1}], ["model_a"], "compare")
        self.assertIn("model_a", str(ctx.exception))
        self.assertIn("available columns", str(ctx.exception))

    def test_as_binary(self):
        self.assertEqual(as_binary("yes", "x"), 1)
        self.assertEqual(as_binary(0, "x"), 0)
        with self.assertRaises(SchemaError):
            as_binary("maybe", "x")

    def test_missing_file(self):
        with self.assertRaises(SchemaError):
            load_rows(EXAMPLES / "does_not_exist.csv")


class TestCLI(unittest.TestCase):
    def test_compare_cli_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            code = main(["compare", str(EXAMPLES / "compare.csv"),
                         "--format", "json", "--out", str(out)])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text())
            self.assertEqual(data["verdict"], "INCONCLUSIVE (underpowered)")
            self.assertEqual(data["metrics"]["n"], 200)

    def test_power_cli(self):
        self.assertEqual(main(["power", "--baseline", "0.8", "--effect", "0.03"]), 0)

    def test_judge_preference_contamination_cli(self):
        self.assertEqual(main(["judge", str(EXAMPLES / "judge.csv"),
                               "--positive-label", "pass"]), 0)
        self.assertEqual(main(["preference", str(EXAMPLES / "preference.jsonl")]), 0)
        self.assertEqual(main([
            "contamination", "--test", str(EXAMPLES / "contamination_test.jsonl"),
            "--corpus", str(EXAMPLES / "contamination_corpus.jsonl")]), 0)

    def test_bad_schema_returns_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            bad.write_text("x,y\n1,2\n")
            self.assertEqual(main(["compare", str(bad)]), 2)

    def test_render_formats(self):
        report = comparison_report(audit_comparison([1, 0, 1], [0, 0, 1]))
        self.assertIn("Verdict", render_report(report, "text"))
        self.assertIn("# EvalForensics", render_report(report, "markdown"))
        json.loads(render_report(report, "json"))


if __name__ == "__main__":
    unittest.main()
