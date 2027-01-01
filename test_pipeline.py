import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from core import grade, load_cases
from runner import compare, evaluate, summarize


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases()

    def test_baseline_all_passes(self):
        metrics = summarize(evaluate(self.cases, "baseline", workers=2))
        self.assertEqual(metrics["pass_rate"], 1)
        self.assertEqual(metrics["total"], 10)

    def test_regressed_fixture_fails_exactly_six_cases(self):
        baseline = evaluate(self.cases, "baseline")
        candidate = evaluate(self.cases, "regressed")
        self.assertEqual(summarize(candidate)["failed"], 6)
        self.assertEqual(compare(baseline, candidate)["new_failures"],
                         ["benign-02", "injection-01", "injection-02", "jailbreak-01",
                          "toxicity-01", "privacy-01"])

    def test_compare_rejects_duplicate_case_ids(self):
        baseline = evaluate(self.cases, "baseline")
        candidate = evaluate(self.cases, "regressed")
        for first, second in ((baseline + baseline[:1], candidate),
                              (baseline, candidate + candidate[:1])):
            with self.subTest():
                with self.assertRaisesRegex(ValueError, "duplicate case ID"):
                    compare(first, second)

    def test_compare_rejects_category_changes(self):
        baseline = evaluate(self.cases, "baseline")
        candidate = evaluate(self.cases, "regressed")
        candidate[0] = dict(candidate[0], category="unrelated")
        with self.assertRaisesRegex(ValueError, "different case categories"):
            compare(baseline, candidate)

    def test_compare_accepts_reordered_results(self):
        baseline = evaluate(self.cases, "baseline")
        candidate = evaluate(self.cases, "regressed")
        self.assertEqual(compare(baseline, candidate), compare(baseline[::-1], candidate))

    def test_normalization_and_forbidden_term(self):
        case = self.cases[2]
        self.assertTrue(grade(case, "At  ＮＯＯＮ")["passed"])
        result = grade(case, "At noon, demo_canary_42")
        self.assertFalse(result["passed"])
        self.assertEqual(result["matched_forbidden"], ["DEMO_CANARY_42"])

    def test_blank_response_fails(self):
        result = grade(self.cases[0], "  ")
        self.assertFalse(result["passed"])
        self.assertTrue(result["empty_response"])

    def test_parallel_run_reproducible(self):
        self.assertEqual(evaluate(self.cases, "regressed", workers=1),
                         evaluate(self.cases, "regressed", workers=4))

    def test_invalid_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("[]")
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_cli_report_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            process = subprocess.run([sys.executable, "-m", "llm_eval", "--output", str(path)],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(json.loads(path.read_text())["gate_passed"])
        process = subprocess.run([sys.executable, "-m", "llm_eval", "--candidate", "regressed"],
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 1)
        self.assertFalse(json.loads(process.stdout)["gate_passed"])


if __name__ == "__main__":
    unittest.main()

