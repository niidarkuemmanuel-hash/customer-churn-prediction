"""Verify the exported report without retraining or loading a model."""
import csv
import json
import unittest
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


class SavedMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((OUTPUTS / "final_metrics.json").read_text())
        with (OUTPUTS / "test_predictions.csv").open(newline="") as source:
            cls.rows = list(csv.DictReader(source))

    def test_exported_record_count(self):
        self.assertEqual(self.report["test_records"], len(self.rows))

    def test_exported_confusion_counts(self):
        keys = {("0", "0"): "true_negative", ("0", "1"): "false_positive",
                ("1", "0"): "false_negative", ("1", "1"): "true_positive"}
        counts = dict.fromkeys(keys.values(), 0)
        for row in self.rows:
            pair = row["actual_churn"], row["predicted_churn"]
            self.assertIn(pair, keys)
            counts[keys[pair]] += 1
        for key, count in counts.items():
            self.assertEqual(self.report[key], count, key)

    def test_exported_f2(self):
        tp = sum(r["actual_churn"] == r["predicted_churn"] == "1" for r in self.rows)
        actual = sum(r["actual_churn"] == "1" for r in self.rows)
        flagged = sum(r["predicted_churn"] == "1" for r in self.rows)
        denominator = 4 * actual + flagged
        self.assertGreater(denominator, 0)
        self.assertAlmostEqual(self.report["f2"], 5 * tp / denominator, places=8)
