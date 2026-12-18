import React, {useState} from "react";
import {MetricCard, DataComponent, Section, useDataApp} from "../../data-app-public.jsx";
import "./dashboard.css";

const pct = x => (x * 100).toFixed(1) + "%";
const dec = x => x.toFixed(3);
const num = x => x.toLocaleString("en-US");
function Matrix({r}) {
  return <table className="matrix" aria-label="Confusion matrix"><thead><tr><th>Actual / predicted</th><th>Retained</th><th>Churn</th></tr></thead><tbody><tr><th>Retained</th><td className="correct"><b>{num(r.true_negative)}</b><small>True negative</small></td><td className="error"><b>{num(r.false_positive)}</b><small>False positive</small></td></tr><tr><th>Churn</th><td className="error"><b>{num(r.false_negative)}</b><small>False negative</small></td><td className="correct"><b>{num(r.true_positive)}</b><small>True positive</small></td></tr></tbody></table>;
}
function Curve({rows,kind,baseline=0,locked}) {
 const X=x=>52+408*x, Y=y=>23+234*(1-y);
 const points=rows.map(r=>X(r.x)+","+Y(r.y)).join(" ");
 const ticks=[0,.25,.5,.75,1]; 
 return <svg className="curve" viewBox="0 0 490 310" role="img" aria-label={kind==="roc"?"ROC curve":"Precision-recall curve"}>
 {ticks.map(v=><g key={v}><line x1={X(v)} y1={Y(0)} x2={X(v)} y2={Y(1)} className="gridline"/><line x1={X(0)} y1={Y(v)} x2={X(1)} y2={Y(v)} className="gridline"/><text x={X(v)} y={Y(0)+20} textAnchor="middle">{v.toFixed(2)}</text><text x={X(0)-9} y={Y(v)+4} textAnchor="end">{v.toFixed(2)}</text></g>)}
 <line x1={X(0)} y1={Y(kind==="roc"?0:baseline)} x2={X(1)} y2={Y(kind==="roc"?1:baseline)} className="base-line"/>
 <polyline points={points} fill="none" className="roc-line" strokeWidth="2.6" strokeLinejoin="round"/>
 <circle cx={X(kind==="roc"?locked.false_positive/(locked.false_positive+locked.true_negative):locked.recall)} cy={Y(kind==="roc"?locked.recall:locked.precision)} r="5" className="operating-dot"><title>Locked operating point</title></circle>
 <text x="256" y="300" textAnchor="middle">{kind==="roc"?"False positive rate":"Recall"}</text>
 <text x="13" y="140" textAnchor="middle" transform="rotate(-90 13 140)">{kind==="roc"?"True positive rate":"Precision"}</text>
 </svg>
}
function Comparison({rows}) {
 return <div className="comparison"><div className="legend"><span><i className="swatch ap"/>Average precision</span><span><i className="swatch auc"/>ROC-AUC</span></div>{rows.map(r=><div className="model-row" key={r.model}><strong>{r.model}</strong><div className="bar-group">{[["average_precision","ap"],["roc_auc","auc"]].map(([k,cl])=><div className="bar-row" key={k}><div className="track"><div className={cl} style={{width:100*r[k]+"%"}}/></div><span>{dec(r[k])}</span></div>)}</div></div>)}</div>;
}
function Explorer({rows,locked}) {
 const defaultIndex=rows.findIndex(r=>r.threshold===locked.threshold);
 const selectThreshold=(value)=>{const next=rows.findIndex(r=>Math.abs(r.threshold-value)<1e-10);if(next>=0)setIndex(next);};
 const [index,setIndex]=useState(defaultIndex);
 const r=rows[index]||locked;
 return <DataComponent id="threshold" queryId="scenarios" title="Retention campaign threshold" kind="table" sourceRows={[r]} displayRows={[r]}>
 <div className="threshold"><div className="threshold-head"><div><span className="muted">Alert threshold</span><strong>{(r.threshold*100).toFixed(2)}%</strong></div><button type="button" onClick={()=>setIndex(defaultIndex)}>Reset to locked threshold</button></div>
 <input aria-valuetext={(r.threshold*100).toFixed(2)+" percent"} aria-label="Churn probability alert threshold" type="range" min="0" max={rows.length-1} step="1" value={index} onChange={e=>setIndex(Number(e.target.value))}/>
 <div className="range-label"><span>0% · more alerts</span><span>100% · fewer alerts</span></div>
 <div className="churn-presets" aria-label="Threshold presets">{[0,0.5,1].map(value=><button type="button" key={value} aria-pressed={r.threshold===value} onClick={()=>selectThreshold(value)}>{value*100}%</button>)}</div>
 <div className="scenario-kpis" aria-live="polite">{[["Flagged",num(r.flagged)],["Recall",pct(r.recall)],["Precision",pct(r.precision)],["F2",pct(r.f2)]].map(([l,v])=><div key={l}><small>{l}</small><b>{v}</b></div>)}</div>
 <Matrix r={r}/><p className="muted">Retrospective scenario, not a new model evaluation. The locked results above do not change. At a threshold with no predicted positives, precision uses zero.</p>
 </div></DataComponent>
}
export function DashboardContent(){
 const {reviewedRows}=useDataApp();
 const locked=reviewedRows("locked",["accuracy","recall","precision","roc_auc","test_records","threshold"]);
 const r=locked[0];
 const scenarios=reviewedRows("scenarios",["threshold","flagged"]);
 const roc=reviewedRows("roc",["x","y"]); const pr=reviewedRows("pr",["x","y"]);
 const cv=reviewedRows("cv",["model","average_precision","roc_auc"]);
 const bands=reviewedRows("bands",["band","records","observed_churn","observed_rate"]);
 const train=reviewedRows("training",["train_records","tuned_ap","raw_brier","calibrated_brier"]);
 if(!r) return <p>Evaluation data unavailable.</p>;
 const t=train[0];
 return <div className="churn-dashboard">
 <header className="intro"><div><div className="eyebrow">TELECOM RETENTION / MODEL ANALYTICS</div><h1>Find the customers<br/>most likely to leave.</h1><p>Calibrated random forest · Iranian Churn dataset · held-out test evaluation</p></div><div className="intro-meta"><strong>{num(r.test_records)}</strong><span>held-out records</span><small>Operating threshold: {(r.threshold*100).toFixed(2)}%</small></div></header>
 <Section kind="metrics" columns={4} spacing="none">
 {[[ "recall","Churn detected",pct(r.recall),"92 of 98 observed churn records"],["precision","Alert precision",pct(r.precision),"92 of 134 alerts were actual churn"],["accuracy","Accuracy",pct(r.accuracy),"Correct predictions across the holdout"],["roc","ROC-AUC",r.roc_auc.toFixed(4),"Ranking discrimination, all thresholds"]].map(([id,title,value,description])=><MetricCard key={id} id={"kpi-"+id} queryId="locked" title={title} value={value} description={description} sourceRows={locked}/>)}
 </Section>
 <Section id="evaluation" title="Locked test evaluation" columns={2}>
 <DataComponent id="confusion" queryId="locked" title="Confusion matrix" kind="table" sourceRows={locked} displayRows={locked}><Matrix r={r}/><div className="note"><strong>{r.true_positive} caught · {r.false_negative} missed</strong><span>{r.false_positive} retained records would receive unnecessary outreach.</span></div></DataComponent>
 <DataComponent id="performance" queryId="locked" title="Model quality" kind="table" sourceRows={locked} displayRows={locked}><div className="quality-grid">{[["F1 score",dec(r.f1)],["F2 score",dec(r.f2)],["Average precision",dec(r.average_precision)],["Brier score",r.brier_score.toFixed(4)]].map(([l,v])=><div key={l}><small>{l}</small><b>{v}</b></div>)}</div><p className="muted">The operating threshold was selected to favor recall using F2 on training-fold predictions, not this holdout.</p></DataComponent>
 </Section>
 <Section id="discrimination" title="Discrimination across thresholds" columns={2}>
 <DataComponent id="roc-curve" queryId="roc" title={"ROC curve · AUC "+r.roc_auc.toFixed(4)} kind="chart" sourceRows={roc} displayRows={roc}><Curve rows={roc} kind="roc" locked={r}/></DataComponent>
 <DataComponent id="pr-curve" queryId="pr" title={"Precision-recall · AP "+r.average_precision.toFixed(4)} kind="chart" sourceRows={pr} displayRows={pr}><Curve rows={pr} kind="pr" baseline={r.actual_churn/r.test_records} locked={r}/></DataComponent>
 </Section>
 <Section id="campaign" title="Campaign planning" columns={2}>
 <Explorer rows={scenarios} locked={r}/>
 <DataComponent id="risk-bands" queryId="bands" title="Risk bands at the locked threshold" kind="table" sourceRows={bands} displayRows={bands}><div className="bands">{bands.map((b,i)=><div className="band" key={b.band}><div><strong>{b.band}</strong><span>{num(b.records)} records</span></div><div className="track"><div className={"band-fill band-"+i} style={{width:100*b.observed_rate+"%"}}/></div><div><small>Observed churn</small><b>{b.observed_churn} · {pct(b.observed_rate)}</b></div></div>)}</div><p className="muted">Below 14.32%, 14.32% to below 50%, and 50% or above. These are illustrative bands, not validated campaign tiers.</p></DataComponent>
 </Section>
 <Section id="development" title="Model development" columns={2}>
 <DataComponent id="comparison" queryId="cv" title="Training cross-validation comparison" kind="chart" sourceRows={cv} displayRows={cv}><Comparison rows={cv}/><p className="muted">Five grouped folds; untuned candidate models. Compare like-for-like training scores, not final test metrics.</p></DataComponent>
 <DataComponent id="calibration" queryId="training" title="Tuning and probability calibration" kind="table" sourceRows={train} displayRows={train}><div className="quality-grid"><div><small>Training records</small><b>{num(t.train_records)}</b></div><div><small>Tuned CV average precision</small><b>{dec(t.tuned_ap)}</b></div><div><small>Raw OOF Brier</small><b>{t.raw_brier.toFixed(4)}</b></div><div><small>Calibrated OOF Brier</small><b>{t.calibrated_brier.toFixed(4)}</b></div></div><p className="muted">{t.candidates} candidates · sigmoid calibration · max depth {t.max_depth} · minimum leaf size {t.min_samples_leaf}. Lower Brier is better.</p></DataComponent>
 </Section>
 <Section id="workflow" title="Recommended retention workflow" columns={1}><DataComponent id="actions" queryId="locked" title="From predictions to decisions" variant="card" sourceRows={locked}><ol className="churn-workflow"><li><strong>Prioritize outreach.</strong> At the locked threshold, 134 of 629 records would enter the alert queue.</li><li><strong>Match intervention to risk.</strong> Use service follow-up and customer support rather than assuming every alert merits a discount.</li><li><strong>Measure incremental impact.</strong> Compare a pilot campaign against a randomized control; track retained customers, intervention costs and net benefit.</li></ol><p className="muted">Historical, single-provider dataset; no current customer identifiers, live scoring, causal savings or external validation. Identical predictor groups were kept together. No real campaign has been tested.</p></DataComponent></Section>
 <footer className="project-credit">Emmanuel Robertson · Business Analytics Portfolio · Source: UCI Iranian Churn dataset (DOI 10.24432/C5JW3Z), CC BY 4.0 · Aggregated saved model outputs</footer>
 </div>
}
