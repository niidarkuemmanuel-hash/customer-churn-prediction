import unittest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]


class TestChurnProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(
            ROOT / "data" / "Customer Churn.csv"
        )

        cls.split = pd.read_csv(
            ROOT / "outputs" / "split_manifest.csv"
        )

        cls.predictions = pd.read_csv(
            ROOT / "outputs" / "test_predictions.csv"
        )

        with open(ROOT / "outputs" / "final_metrics.json") as f:
            cls.metrics = json.load(f)

        with open(ROOT / "outputs" / "calibration_results.json") as f:
            cls.calibration = json.load(f)

    def test_dataset_dimensions(self):
        self.assertEqual(self.data.shape, (3150, 14))

    def test_missing_values(self):
        self.assertEqual(self.data.isna().sum().sum(), 0)

    def test_binary_target(self):
        self.assertEqual(set(self.data["Churn"]), {0, 1})

    def test_split_integrity(self):
        self.assertTrue(self.split["row_index"].is_unique)

        self.assertEqual(
            set(self.split["row_index"]),
            set(range(len(self.data)))
        )

        self.assertEqual(set(self.split["split"]), {"train", "test"})

    def test_group_leakage(self):
        train = self.split[self.split["split"] == "train"]
        test = self.split[self.split["split"] == "test"]

        self.assertTrue(
            set(train["group_id"]).isdisjoint(test["group_id"])
        )

    def test_holdout_predictions(self):
        test = self.split[self.split["split"] == "test"]

        self.assertTrue(
            self.predictions["row_index"].is_unique
        )

        self.assertEqual(
            set(test["row_index"]),
            set(self.predictions["row_index"])
        )

        np.testing.assert_array_equal(
            self.data.iloc[self.predictions["row_index"]]["Churn"],
            self.predictions["actual_churn"]
        )

    def test_probability_range(self):
        probabilities = self.predictions["churn_probability"]

        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(probabilities.between(0, 1).all())

    def test_threshold_consistency(self):
        self.assertAlmostEqual(
            self.metrics["threshold"],
            self.calibration["threshold"]
        )

        expected = (
            self.predictions["churn_probability"]
            >= self.metrics["threshold"]
        ).astype(int)

        np.testing.assert_array_equal(
            expected,
            self.predictions["predicted_churn"]
        )

    def test_evaluation_metrics(self):
        y = self.predictions["actual_churn"]
        pred = self.predictions["predicted_churn"]
        prob = self.predictions["churn_probability"]

        calculated = {
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob),
            "average_precision": average_precision_score(y, prob),
            "brier_score": brier_score_loss(y, prob)
        }

        for metric, value in calculated.items():
            self.assertAlmostEqual(
                value, self.metrics[metric], places=8
            )

    def test_confusion_matrix(self):
        tn, fp, fn, tp = confusion_matrix(
            self.predictions["actual_churn"],
            self.predictions["predicted_churn"],
            labels=[0, 1]
        ).ravel()

        self.assertEqual(
            (tn, fp, fn, tp),
            (489, 42, 6, 92)
        )

    def test_saved_artifacts(self):
        required = [
            "outputs/churn_model.joblib",
            "outputs/model_evaluation.png",
            "notebooks/Customer_Churn_Prediction.ipynb",
            "dashboard/index.html"
        ]

        for file in required:
            self.assertTrue(
                (ROOT / file).is_file(),
                f"Missing artifact: {file}"
            )


if __name__ == "__main__":
    unittest.main()
