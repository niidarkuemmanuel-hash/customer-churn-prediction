from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df = pd.read_csv(OUT / "test_predictions.csv")

with open(OUT / "final_metrics.json") as f:
    metrics = json.load(f)

y = df["actual_churn"]
p = df["churn_probability"]
pred = df["predicted_churn"]

sns.set_theme(style="whitegrid")

navy = "#14253D"
blue = "#315FCA"

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Confusion matrix
cm = confusion_matrix(y, pred, labels=[0, 1])

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Retained", "Churned"],
    yticklabels=["Retained", "Churned"],
    ax=axes[0, 0]
)

axes[0, 0].set_title("Confusion Matrix")
axes[0, 0].set_xlabel("Predicted")
axes[0, 0].set_ylabel("Actual")

# ROC curve
fpr, tpr, _ = roc_curve(y, p)

axes[0, 1].plot(
    fpr, tpr, color=blue,
    linewidth=2,
    label=f"ROC-AUC: {metrics['roc_auc']:.4f}"
)

axes[0, 1].plot([0, 1], [0, 1], "--", color="grey")
axes[0, 1].set_title("ROC Curve")
axes[0, 1].set_xlabel("False Positive Rate")
axes[0, 1].set_ylabel("True Positive Rate")
axes[0, 1].legend()

# Precision-recall curve
precision, recall, _ = precision_recall_curve(y, p)

axes[1, 0].plot(recall, precision, color=blue, linewidth=2)
axes[1, 0].axhline(y.mean(), linestyle="--", color="grey")
axes[1, 0].set_title(
    f"Precision-Recall | AP: {metrics['average_precision']:.4f}"
)
axes[1, 0].set_xlabel("Recall")
axes[1, 0].set_ylabel("Precision")

# Final performance metrics
labels = ["Accuracy", "Precision", "Recall", "F1-score"]

values = [
    metrics["accuracy"],
    metrics["precision"],
    metrics["recall"],
    metrics["f1"]
]

bars = axes[1, 1].barh(labels, values, color=blue)
axes[1, 1].bar_label(
    bars,
    labels=[f"{v:.1%}" for v in values],
    padding=4
)

axes[1, 1].set_xlim(0, 1.12)
axes[1, 1].set_title("Independent Test Performance")

fig.suptitle(
    "Customer Churn Prediction | Final Model Evaluation",
    fontsize=20,
    fontweight="bold",
    color=navy
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    OUT / "model_evaluation.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("PASS: Model evaluation visualisation generated.")
