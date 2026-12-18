from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score,
    average_precision_score, brier_score_loss,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "Customer Churn.csv")
manifest = pd.read_csv(ROOT / "outputs" / "split_manifest.csv")

train = manifest["split"] == "train"
test = manifest["split"] == "test"

excluded = ["Churn", "Status", "Age", "Age Group", "Customer Value"]

X = df.drop(columns=excluded)
y = df["Churn"]

X_train, y_train = X.loc[train], y.loc[train]
X_test, y_test = X.loc[test], y.loc[test]

groups = manifest.loc[train, "group_id"]

with open(ROOT / "outputs" / "best_params.json") as f:
    params = json.load(f)

with open(ROOT / "outputs" / "calibration_results.json") as f:
    calibration = json.load(f)

threshold = calibration["threshold"]

base = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=1,
    **params
)

if calibration["selected_method"] == "sigmoid":
    cv = StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=42
    )

    splits = list(cv.split(X_train, y_train, groups))

    model = CalibratedClassifierCV(
        estimator=base,
        method="sigmoid",
        cv=splits,
        ensemble=False,
        n_jobs=1
    )
else:
    model = base

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

metrics = {
    "test_records": len(y_test),
    "threshold": threshold,
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1": f1_score(y_test, predictions, zero_division=0),
    "f2": fbeta_score(y_test, predictions, beta=2, zero_division=0),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "average_precision": average_precision_score(y_test, probabilities),
    "brier_score": brier_score_loss(y_test, probabilities),
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp)
}

print("\nFINAL INDEPENDENT TEST RESULTS")
print(json.dumps(metrics, indent=2))

with open(ROOT / "outputs" / "final_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

pd.DataFrame({
    "row_index": X_test.index,
    "actual_churn": y_test.to_numpy(),
    "churn_probability": probabilities,
    "predicted_churn": predictions
}).to_csv(ROOT / "outputs" / "test_predictions.csv", index=False)

joblib.dump({
    "model": model,
    "threshold": threshold,
    "features": list(X.columns)
}, ROOT / "outputs" / "churn_model.joblib")

print("\nFinal model and evaluation results saved.")
