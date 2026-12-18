from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "Customer Churn.csv")

excluded = ["Churn", "Status", "Age", "Age Group", "Customer Value"]

X = df.drop(columns=excluded)
y = df["Churn"]

groups = X.groupby(list(X.columns), sort=False).ngroup()

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

assert set(groups.iloc[train_idx]).isdisjoint(
    groups.iloc[test_idx]
)

print("Selected features:", len(X.columns))
print("Training records:", len(train_idx))
print("Testing records:", len(test_idx))
print("Training churn rate:", round(y.iloc[train_idx].mean()*100, 2))
print("Testing churn rate:", round(y.iloc[test_idx].mean()*100, 2))

manifest = pd.DataFrame({
    "row_index": range(len(df)),
    "group_id": groups,
    "split": "train"
})

manifest.loc[test_idx, "split"] = "test"
manifest.to_csv(ROOT / "outputs" / "split_manifest.csv", index=False)

print("PASS: No identical predictor groups cross the split.")
