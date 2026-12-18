# Customer Retention Intelligence — Emmanuel Robertson (v2)

Open `index.html` in a modern browser, not a static file preview. This revision sets the export status to complete and adds 0%, 50%, and 100% threshold preset buttons. The portable HTML contains all aggregate data and runtime assets; no Node server is needed. From the repository root, optionally use `python3 -m http.server 8000` and visit `http://localhost:8000/dashboard/`.

## Verification
- Confirm headline recall 93.9%, precision 68.7%, accuracy 92.4%, ROC-AUC 0.9773.
- Confirm confusion matrix TN 489, FP 42, FN 6, TP 92.
- Move the alert threshold slider down to 0%; all 629 records should be flagged. At 50%, 83 records should be flagged; at 100%, zero. Reset restores 134 alerts at 14.32%. Locked KPIs must remain unchanged.
- Try the theme option in the dashboard toolbar, and narrow the browser to a mobile viewport.
- The data export was reconciled against the saved 629 predictions and 14 reported metrics. Static component checks passed. Browser interaction verification remains to be completed locally because the available Chromium executable was missing in the build environment.

## Source and reproduction
The authored React composition and CSS are in `source/`, alongside the aggregate snapshot and Python builder. They are reference source for the exported Data app, not a standalone npm project. The portable index includes the built runtime. To regenerate the aggregate data in the existing project virtual environment:
```bash
python dashboard/source/build_snapshot.py outputs dashboard/source/snapshot.json
```
Regenerating the snapshot alone does not rewrite the compiled HTML. Rebuilding the UI requires the Data app authoring runtime; do not substitute new metrics by editing the HTML manually. The dashboard includes no individual row IDs or probabilities.

## Interpretation
The primary model was a tuned random forest with sigmoid calibration and a threshold selected on training folds. The locked results use a disjoint grouped holdout. Threshold exploration is descriptive on those same labeled test records, not a mechanism to select a new production threshold. Risk bands are illustrative. No actual retention campaign or savings were measured. Source: UCI Iranian Churn, https://doi.org/10.24432/C5JW3Z (CC BY 4.0).
