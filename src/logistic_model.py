from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "Customer Churn.csv")
manifest = pd.read_csv(ROOT / "outputs" / "split_manifest.csv")

train = manifest["split"] == "train"
excluded = ["Churn", "Status", "Age", "Age Group", "Customer Value"]

X = df.drop(columns=excluded).loc[train]
y = df.loc[train, "Churn"]
groups = manifest.loc[train, "group_id"]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

results = cross_validate(
    model, X, y,
    groups=groups,
    cv=cv,
    scoring=scoring
)

summary = pd.DataFrame({
    "metric": list(scoring),
    "mean": [results[f"test_{m}"].mean() for m in scoring],
    "std": [results[f"test_{m}"].std() for m in scoring]
})

print(summary.round(4).to_string(index=False))

summary.to_csv(ROOT / "outputs" / "logistic_metrics.csv", index=False)
