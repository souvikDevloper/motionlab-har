const $ = id => document.getElementById(id);
const percent = n=>n==null?"—":(n*100).toFixed(1)+"%";
const digits = (n, places=2)=>n==null?"—":n.toFixed(places);
const tables = (id, headers, rows)=>{
  const el=$(id);el.replaceChildren();const head=el.createTHead(), hr=head.insertRow(), body=el.createTBody();
  for(const label of headers){
    const cell=document.createElement("th");cell.scope="col";cell.textContent=label;hr.append(cell);
  }
  for(const row of rows){
    const tr=body.insertRow();for(const item of row)tr.insertCell().textContent=item;
  }
};
const stats=(id, entries)=>$(id).replaceChildren(...entries.map(([label,value])=>{
  const box=document.createElement("div");box.className="warning-stat";
  const caption=document.createElement("span");caption.textContent=label;
  const number=document.createElement("strong");number.textContent=value;
  box.append(number,caption);return box;
}));
const json=async url=>{
  const res=await fetch(url);if(!res.ok)throw new Error("Missing benchmark");
  return res.json();
};
function drawWarning(data) {
  const v=data.models[$("warning-model").value];
  stats("warning-metrics", [["Evaluable events warned",v.warned_onsets+" / "+v.evaluable_onsets],
    ["False alerts / eligible minute",digits(v.false_alerts_per_minute)],
    ["Median successful warning lead",v.lead_median_seconds==null?"—":digits(v.lead_median_seconds)+" s"],
    ["Window AP (baseline: "+percent(v.window_positive_rate)+")",percent(v.window_average_precision)]]);
  $("warning-coverage").textContent=data.participants+" participants · "+data.recordings+" recordings · "+v.evaluable_onsets+
    " of "+v.annotated_onsets+" annotated onsets had an eligible pre-event window. "+
    v.false_alerts+" false alerts over "+digits(v.eligible_minutes,1)+" eligible minutes.";
  tables("warning-folds",["Held-out participant","Warnings / eligible events","False alerts / min","Median lead"],
    v.folds.map((f,i)=>[i+1,f.warned_onsets+" / "+f.evaluable_onsets,digits(f.false_alerts_per_minute),
      f.lead_median_seconds==null?"—":digits(f.lead_median_seconds)+" s"]));
}
function drawCase(data) {
  stats("case-metrics", [["Participants analyzed",data.evaluable_subjects],["Diagnosed / control",
    data.known_parkinsons+" / "+data.controls],["Logistic AUROC · protocol mean",digits(data.models.logistic.macro_study_auroc,3)],
    ["Extra Trees AUROC · protocol mean",digits(data.models.extra_trees.macro_study_auroc,3)]]);
  tables("case-folds",["Held-out protocol","Participants","Logistic AUROC","Extra Trees AUROC"],
    data.models.logistic.folds.map((f,i)=>[f.held_out_protocol,f.subjects,digits(f.roc_auc,3),
      digits(data.models.extra_trees.folds[i].roc_auc,3)]));
  tables("stage-audit",["Recorded Hoehn & Yahr stage","Cases","Logistic sensitivity (95% CI)","Extra Trees sensitivity (95% CI)"],
    data.models.logistic.stage_audit.map((g,i)=>{
      const pct=t=>t.predicted_positive+"/"+t.cases+" · "+percent(t.sensitivity)+" ("+t.wilson_ci.map(percent).join("–")+")";
      return [g.hoehn_yahr,g.cases,pct(g),pct(data.models.extra_trees.stage_audit[i])];
    }));
  $("case-exclusions").textContent=Object.entries(data.exclusions).map(([reason,n])=>n+" "+reason).join(" · ");
}
json("data/gait-warning.json").then(d=>{
  drawWarning(d);$("warning-model").addEventListener("change",()=>drawWarning(d));
}).catch(()=>$("warning-metrics").textContent="Could not load the event benchmark. Reload to retry.");
json("data/gait-case-control.json").then(drawCase)
  .catch(()=>$("case-metrics").textContent="Could not load the case-control benchmark. Reload to retry.");

if ($("transformer-table")) {
  json("data/gait-transformer.json").then(d=>{
    const order=[["extra_trees","Extra Trees"],["transformer","Patch transformer"]];
    tables("transformer-table",["Model","Events warned","False alerts / min","Median lead","Window AP"],
      order.map(([id,name])=>{
        const m=d.models[id];
        return [name,m.warned_onsets+" / "+m.evaluable_onsets,digits(m.false_alerts_per_minute),
          m.lead_median_seconds==null?"—":digits(m.lead_median_seconds)+" s",percent(m.window_average_precision)];
      }));
    $("transformer-status").textContent=d.transformer.parameters.toLocaleString()+" trainable transformer parameters · "
      +d.participants+" participants · one fixed run configuration. Ranking better by window AP does not prove better alerting.";
  }).catch(()=>$("transformer-status").textContent="Could not load the matched benchmark. Reload to retry.");
}
