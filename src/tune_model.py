from pathlib import Path
import json
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "Customer Churn.csv")
manifest = pd.read_csv(ROOT / "outputs" / "split_manifest.csv")

train = manifest["split"] == "train"

excluded = ["Churn", "Status", "Age", "Age Group", "Customer Value"]

X = df.drop(columns=excluded).loc[train]
y = df.loc[train, "Churn"]
groups = manifest.loc[train, "group_id"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=1
)

param_grid = {
    "max_depth": [8, 12],
    "min_samples_leaf": [3, 5],
    "class_weight": [None, "balanced"]
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="average_precision",
    cv=cv,
    n_jobs=1,
    verbose=1
)

search.fit(X, y, groups=groups)

print("\nBEST PARAMETERS")
print(search.best_params_)

print("\nBEST CROSS-VALIDATION AVERAGE PRECISION")
print(round(search.best_score_, 4))

results = pd.DataFrame(search.cv_results_)
results.to_csv(ROOT / "outputs" / "tuning_results.csv", index=False)

with open(ROOT / "outputs" / "best_params.json", "w") as f:
    json.dump(search.best_params_, f, indent=2)

print("\nModel optimisation completed successfully.")
