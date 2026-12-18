from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    brier_score_loss,
    average_precision_score,
    precision_recall_curve
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "Customer Churn.csv")
manifest = pd.read_csv(ROOT / "outputs" / "split_manifest.csv")

train = manifest["split"] == "train"

excluded = ["Churn", "Status", "Age", "Age Group", "Customer Value"]

X = df.drop(columns=excluded).loc[train].reset_index(drop=True)
y = df.loc[train, "Churn"].reset_index(drop=True)
groups = manifest.loc[train, "group_id"].reset_index(drop=True)

with open(ROOT / "outputs" / "best_params.json") as f:
    params = json.load(f)

def make_model():
    return RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=1,
        **params
    )

outer = StratifiedGroupKFold(
    n_splits=5, shuffle=True, random_state=42
)

raw = np.zeros(len(y))
calibrated = np.zeros(len(y))

for fold, (tr, va) in enumerate(
    outer.split(X, y, groups), start=1
):
    print(f"Processing fold {fold}/5")

    Xt, yt = X.iloc[tr], y.iloc[tr]
    Xv = X.iloc[va]

    model = make_model()
    model.fit(Xt, yt)
    raw[va] = model.predict_proba(Xv)[:, 1]

    inner = StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=42
    )

    inner_splits = list(
        inner.split(Xt, yt, groups.iloc[tr])
    )

    cal = CalibratedClassifierCV(
        estimator=make_model(),
        method="sigmoid",
        cv=inner_splits,
        ensemble=False,
        n_jobs=1
    )

    cal.fit(Xt, yt)
    calibrated[va] = cal.predict_proba(Xv)[:, 1]

raw_brier = brier_score_loss(y, raw)
cal_brier = brier_score_loss(y, calibrated)

method = "sigmoid" if cal_brier < raw_brier else "uncalibrated"
p = calibrated if method == "sigmoid" else raw

precision, recall, thresholds = precision_recall_curve(y, p)

f2 = (
    5 * precision[:-1] * recall[:-1]
    / np.maximum(4 * precision[:-1] + recall[:-1], 1e-12)
)

best = int(np.argmax(f2))

summary = {
    "raw_brier": float(raw_brier),
    "calibrated_brier": float(cal_brier),
    "selected_method": method,
    "threshold": float(thresholds[best]),
    "precision": float(precision[best]),
    "recall": float(recall[best]),
    "f2": float(f2[best]),
    "average_precision": float(average_precision_score(y, p))
}

print("\nCALIBRATION AND THRESHOLD RESULTS")
print(json.dumps(summary, indent=2))

with open(ROOT / "outputs" / "calibration_results.json", "w") as f:
    json.dump(summary, f, indent=2)
