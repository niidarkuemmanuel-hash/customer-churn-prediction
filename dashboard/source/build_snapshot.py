"""Generate aggregate-only dashboard data from the saved model outputs."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score, roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, roc_curve, precision_recall_curve)

OUT = Path(sys.argv[1] if len(sys.argv)>1 else "outputs")
DEST = Path(sys.argv[2] if len(sys.argv)>2 else "dashboard/source/snapshot.json")
def load(name): return json.loads((OUT/name).read_text())
p = pd.read_csv(OUT/"test_predictions.csv")
m = load("final_metrics.json")
s = pd.read_csv(OUT/"split_manifest.csv")
c = load("calibration_results.json")
params = load("best_params.json")
y = p.actual_churn.to_numpy(); prob = p.churn_probability.to_numpy()
assert p.row_index.is_unique and s.row_index.is_unique
assert set(p.row_index)==set(s.loc[s.split=="test","row_index"])
assert not set(s.loc[s.split=="test","group_id"]) & set(s.loc[s.split=="train","group_id"])
assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
assert np.array_equal(p.predicted_churn, prob>=m["threshold"])
def scenario(t):
    pred = prob>=t
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(threshold=float(t), flagged=tp+fp, accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0), f2=fbeta_score(y,pred,beta=2,zero_division=0), true_negative=tn,false_positive=fp,false_negative=fn,true_positive=tp)
locked = dict(scenario(m["threshold"]),test_records=len(y),roc_auc=roc_auc_score(y,prob),average_precision=average_precision_score(y,prob),brier_score=brier_score_loss(y,prob),actual_churn=int(y.sum()))
for k,v in m.items(): assert np.isclose(locked[k],v), (k,locked[k],v)
assert np.isclose(c["threshold"],m["threshold"])
curves=[]
fpr,tpr,_=roc_curve(y,prob)
prec,rec,_=precision_recall_curve(y,prob)
roc=[dict(x=float(x),y=float(v)) for x,v in zip(fpr,tpr)]
pr=[dict(x=float(x),y=float(v)) for x,v in zip(rec[::-1],prec[::-1])]
cv=[]
for label,file in [("Baseline","baseline"),("Logistic regression","logistic"),("Decision tree","decision_tree"),("Random forest","random_forest")]:
    d=pd.read_csv(OUT/(file+"_metrics.csv")).set_index("metric")
    cv.append(dict(model=label,**{k:float(v) for k,v in d["mean"].items()},**{k+"_std":float(v) for k,v in d["std"].items()}))
bands=[]
for label,mask in [("Below operating threshold",prob<m["threshold"]),("Elevated", (prob>=m["threshold"])&(prob<.5)),("High",prob>=.5)]:
    n=int(mask.sum()); churn=int(y[mask].sum())
    bands.append(dict(band=label,records=n,observed_churn=churn,observed_rate=churn/n if n else 0))
tuning=pd.read_csv(OUT/"tuning_results.csv")
best=tuning.loc[tuning.rank_test_score==1].iloc[0]
def q(rows,files,method):
    return {"rows":rows,"source":{"label":"Saved project outputs","tables":files,"methods":[method]}}
queries={
"locked":q([locked],["final_metrics.json","test_predictions.csv","split_manifest.csv"],"Recomputed from 629 held-out predictions; threshold fixed using training folds."),
"scenarios":q([scenario(t) for t in sorted(set(np.linspace(0,1,201).tolist()+[m["threshold"]]))],["test_predictions.csv"],"Retrospective threshold scenarios on the same labeled holdout; no model refitting."),
"roc":q(roc,["test_predictions.csv"],"ROC curve using held-out probabilities."),
"pr":q(pr,["test_predictions.csv"],"Precision-recall curve using held-out probabilities."),
"cv":q(cv,["baseline_metrics.csv","logistic_metrics.csv","decision_tree_metrics.csv","random_forest_metrics.csv"],"Five-fold grouped training cross-validation, mean and standard deviation."),
"bands":q(bands,["test_predictions.csv","final_metrics.json"],"Illustrative probability bands using locked threshold and 0.50; observed test outcomes."),
"training":q([dict(train_records=int((s.split=="train").sum()),dataset_records=len(s),cv_folds=5,candidates=len(tuning),tuned_ap=float(best.mean_test_score),**c,**params)],["split_manifest.csv","tuning_results.csv","calibration_results.json","best_params.json"],"Saved training-only tuning and calibration; split groups verified disjoint.")
}
snapshot={"surface":"dashboard","title":"Customer Retention Intelligence","generatedAt":"2026-12-18T08:08:00Z","buildStatus":"complete","filters":[],"queries":queries}
DEST.parent.mkdir(parents=True,exist_ok=True)
DEST.write_text(json.dumps(snapshot,indent=2,allow_nan=False))
print(f"PASS: {len(y)} held-out predictions, {len(m)} matching saved metrics, disjoint groups; {len(queries['scenarios']['rows'])} threshold scenarios.")
