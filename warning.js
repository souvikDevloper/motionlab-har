import { FS, FEATURES, IMU_MEASURED, resample, gaitBiomarkers, driftScore, alertLevel } from "./gait-features.js";

const $ = id => document.getElementById(id);
const ENGINE_IDX = [0, 1, 2, 3, 6, 7];          // engine inputs inside the 12-feature vector
const STORE = "neurogait.sessions.v1";
const state = { engine: null, suite: null, fogData: null, transformer: null, har: null, last: null, dt: {} };
const pct = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
const num = (v, p = 2) => v == null ? "—" : Number(v).toFixed(p);

/* ---------- ONNX worker ---------- */
const worker = new Worker("predict-worker.js");
const pending = new Map(); let nextId = 0;
worker.onmessage = ({ data }) => { const p = pending.get(data.id); if (!p) return; pending.delete(data.id); data.error ? p.reject(new Error(data.error)) : p.resolve(data); };
function scoreBiomarkers(rows) {
  const values = new Float32Array(rows.length * 6);
  rows.forEach((r, n) => ENGINE_IDX.forEach((i, k) => { values[n * 6 + k] = r[i]; }));
  return new Promise((resolve, reject) => { const id = ++nextId; pending.set(id, { resolve, reject }); worker.postMessage({ type: "biomarker", values, count: rows.length, dim: 6, id }, [values.buffer]); })
    .then(r => rows.map((_, n) => Array.from(r.scores.slice(n * 3, n * 3 + 3))));
}
const json = async url => { const r = await fetch(url); if (!r.ok) throw new Error("Missing " + url); return r.json(); };

/* ---------- helpers ---------- */
function stats(el, items) {
  el.replaceChildren(...items.map(([v, label]) => { const d = document.createElement("div"); d.className = "ng-stat"; d.innerHTML = `<strong></strong><span></span>`; d.firstChild.textContent = v; d.lastChild.textContent = label; return d; }));
}
function table(el, head, rows) {
  el.replaceChildren();
  const tr = el.createTHead().insertRow(); head.forEach(h => { const th = document.createElement("th"); th.textContent = h; tr.append(th); });
  const body = el.createTBody(); rows.forEach(r => { const row = body.insertRow(); r.forEach(c => { row.insertCell().textContent = c; }); });
}
const fill12 = () => { const h = state.suite.browser_biomarker_engine.clinical_profiles.healthy_baseline.slice(); const e = state.engine.clinical_profiles.healthy_baseline; ENGINE_IDX.forEach((i, k) => { h[i] = e[k]; }); return h; };
function profileVector(key) { const v = fill12(); state.engine.clinical_profiles[key].forEach((x, k) => { v[ENGINE_IDX[k]] = x; }); return v; }
const plotLayout = extra => ({ paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: "#a9c6c9", family: "Segoe UI, sans-serif", size: 12 }, margin: { l: 48, r: 48, t: 20, b: 44 }, legend: { orientation: "h", y: 1.12 }, xaxis: { gridcolor: "#21434d", zeroline: false }, yaxis: { gridcolor: "#21434d", zeroline: false }, ...extra });

/* ---------- gait check ---------- */
function stageWords(s) { return s < 0.8 ? ["Typical pattern", "#80d8b4"] : s < 1.6 ? ["Mild change", "#d5d86a"] : s < 2.3 ? ["Moderate change", "#f59e0b"] : ["Marked change", "#f2675a"]; }
function showResult(bio, scores, source, note) {
  const [pd, cog, stage] = scores;
  state.last = { bio, scores, source, date: new Date().toISOString() };
  $("result").hidden = false;
  const frac = Math.min(1, stage / 3), [label, color] = stageWords(stage);
  const fillEl = $("gauge-fill"); fillEl.style.stroke = color; requestAnimationFrame(() => { fillEl.style.strokeDashoffset = String(252 * (1 - frac)); });
  $("stage-value").textContent = stage.toFixed(2);
  $("stage-text").textContent = `${label}. Scaled to the Hoehn & Yahr range of the training cohort; it is a similarity score, not a clinical stage.`;
  const ref = state.engine.healthy_reference, cvRatio = bio[1] / ref.p90[1];
  const bars = [
    ["Parkinsonian gait pattern", pd, "#f59e0b"],
    ["Cognitive-load gait pattern", cog, "#a78bfa"],
    ["Stride variability vs healthy 90th pct", Math.min(1, cvRatio / 2), "#38bdf8"],
  ];
  $("risk-bars").replaceChildren(...bars.map(([name, v, c]) => {
    const row = document.createElement("div"); row.className = "ng-bar";
    row.innerHTML = `<span></span><div class="t"><i style="background:${c}"></i></div><b></b>`;
    row.children[0].textContent = name; row.children[2].textContent = name.startsWith("Stride") ? (cvRatio * 100).toFixed(0) + "%" : Math.round(v * 100) + "%";
    requestAnimationFrame(() => { row.querySelector("i").style.width = (v * 100).toFixed(1) + "%"; });
    return row;
  }));
  $("source-badge").textContent = note;
  if ($("watch-ring")) {
    $("watch-ring").style.borderColor = color;
    $("watch-ring").style.boxShadow = `0 0 22px ${color}44`;
    $("watch-status").textContent = stage < 0.8 ? "STAGE 0" : stage < 1.6 ? "MILD DRIFT" : stage < 2.3 ? "STAGE 2" : "CHECK-UP";
    $("watch-sub").textContent = label;
    $("watch-cadence").textContent = `${Math.round(bio[0] * 120)} spm`;
    $("watch-cv").textContent = `CV ${(bio[1] * 100).toFixed(1)}%`;
    $("watch-cta").textContent = stage < 1.3 ? "✓ Baseline Stable" : stage < 2.0 ? "⚠ Monitor Weekly" : "🩺 Doctor Check-up";
    $("watch-cta").style.color = color;
  }
  table($("bio-table"), ["Biomarker", "This walk", "Healthy median", "Used by model"], FEATURES.map(([, name], i) => {
    const k = ENGINE_IDX.indexOf(i);
    return [name, num(bio[i], 4), k >= 0 ? num(ref.median[k], 4) : "—", k >= 0 ? "yes" : "no (shown only)"];
  }));
  $("save-note").textContent = "";
  $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
}
async function analyzeAcc(acc, source) {
  const g = gaitBiomarkers(acc, fill12());
  const [scores] = await scoreBiomarkers([g.modelInput]);
  showResult(g.measured, scores, source, `${source} · ${g.seconds.toFixed(0)} s · ${g.steps} steps · ${g.cadenceSpm.toFixed(0)} steps/min · model uses 6 timing features measured by the phone`);
  return g;
}
$("profile").addEventListener("change", async e => {
  if (!e.target.value) return;
  const v = profileVector(e.target.value), [scores] = await scoreBiomarkers([v]);
  showResult(v, scores, "cohort:" + e.target.value, "Cohort median profile from PhysioNet GaitPDB (insole recordings)");
});

/* phone recording */
async function recordWalk(seconds = 30) {
  if (typeof DeviceMotionEvent === "undefined") throw new Error("This device has no motion sensor API. Use a phone, upload a CSV, or pick a demo profile.");
  if (typeof DeviceMotionEvent.requestPermission === "function" && (await DeviceMotionEvent.requestPermission()) !== "granted") throw new Error("Motion permission was denied.");
  const t = [], ax = [], ay = [], az = [];
  const onMotion = ev => { const a = ev.accelerationIncludingGravity; if (!a || a.x == null) return; t.push(performance.now() / 1000); ax.push(a.x / 9.80665); ay.push(a.y / 9.80665); az.push(a.z / 9.80665); };
  for (let c = 3; c > 0; c--) { $("rec-status").textContent = `Start walking in ${c}…`; await new Promise(r => setTimeout(r, 1000)); }
  window.addEventListener("devicemotion", onMotion);
  document.querySelector(".ng-progress").hidden = false;
  const start = performance.now();
  await new Promise(resolve => {
    const tick = () => {
      const el = (performance.now() - start) / 1000;
      $("rec-bar").style.width = Math.min(100, el / seconds * 100) + "%";
      $("rec-status").textContent = t.length ? `Recording… ${Math.max(0, seconds - el).toFixed(0)} s left · ${t.length} samples` : "Waiting for sensor data…";
      if (el > 2 && !t.length) { resolve(); return; }
      el >= seconds ? resolve() : requestAnimationFrame(tick);
    };
    tick();
  });
  window.removeEventListener("devicemotion", onMotion);
  document.querySelector(".ng-progress").hidden = true;
  if (t.length < 100) throw new Error("No motion data arrived. Open this page on a phone over HTTPS (or localhost) and allow motion access.");
  const [rx, ry, rz] = resample(t, [ax, ay, az]);
  return Array.from(rx, (_, i) => [rx[i], ry[i], rz[i]]);
}
$("record").addEventListener("click", async () => {
  $("record").disabled = true;
  try { const acc = await recordWalk(30); $("rec-status").textContent = "Analysing…"; await analyzeAcc(acc, "Phone recording"); $("rec-status").textContent = "Done."; }
  catch (err) { $("rec-status").textContent = err.message; }
  finally { $("record").disabled = false; }
});

/* CSV upload */
function parseImuCsv(text) {
  const lines = text.trim().split(/\r?\n/); const head = lines.shift().split(",").map(h => h.trim().toLowerCase().replace(/^\ufeff/, ""));
  const col = n => head.indexOf(n), ix = col("acc_x"), iy = col("acc_y"), iz = col("acc_z"), it = col("timestamp_s");
  if ([ix, iy, iz].some(i => i < 0)) throw new Error("CSV needs columns acc_x, acc_y, acc_z (optional timestamp_s).");
  const rows = lines.map(l => l.split(",").map(Number)).filter(r => r.every(Number.isFinite));
  let acc = rows.map(r => [r[ix], r[iy], r[iz]]);
  const g = acc.map(r => Math.hypot(...r)).sort((a, b) => a - b)[acc.length >> 1];
  if (g > 4) acc = acc.map(r => r.map(v => v / 9.80665));            // m/s² → g
  if (it >= 0) { const t = rows.map(r => r[it]); const [a, b, c] = resample(t, [0, 1, 2].map(k => acc.map(r => r[k]))); acc = Array.from(a, (_, i) => [a[i], b[i], c[i]]); }
  return acc;
}
$("csv").addEventListener("change", async e => {
  const f = e.target.files[0]; if (!f) return;
  try { $("rec-status").textContent = "Analysing " + f.name + "…"; await analyzeAcc(parseImuCsv(await f.text()), "Uploaded CSV"); $("rec-status").textContent = "Done."; }
  catch (err) { $("rec-status").textContent = err.message; }
});
if ($("sample-walk")) $("sample-walk").addEventListener("click", async () => {
  try {
    $("rec-status").textContent = "Loading real 22 s smartphone walking IMU trace…";
    const res = await fetch("downloads/sample_walk.csv");
    if (!res.ok) throw new Error("Sample walk CSV missing.");
    await analyzeAcc(parseImuCsv(await res.text()), "UCI Smartphone IMU Walk");
    $("rec-status").textContent = "Analysed real held-out smartphone walking signal via ONNX WebAssembly.";
  } catch (err) { $("rec-status").textContent = err.message; }
});

/* ---------- longitudinal tracker ---------- */
const load = () => { try { return JSON.parse(localStorage.getItem(STORE)) || []; } catch { return []; } };
const store = s => localStorage.setItem(STORE, JSON.stringify(s));
$("save").addEventListener("click", () => { if (!state.last) return; const s = load(); s.push(state.last); store(s); $("save-note").textContent = `Saved. ${s.length} walk(s) in your trend.`; drawTrend(); });
$("clear").addEventListener("click", () => { if (confirm("Delete all saved walks from this browser?")) { localStorage.removeItem(STORE); drawTrend(); } });
function computeTrend(sessions) {
  if (sessions.length < 6) return null;
  const base = sessions.slice(0, 5).map(s => s.bio);
  const drift = sessions.map((s, i) => i < 5 ? driftScore(base.filter((_, j) => j !== i), s.bio) : driftScore(base, s.bio));
  const levels = drift.map((_, i) => i < 5 ? 0 : alertLevel(drift.slice(5, i + 1)));
  return { drift, levels };
}
function drawTrend() {
  const s = load(), box = $("alert-box"), tr = computeTrend(s);
  if (!tr) {
    box.dataset.level = "none"; $("alert-title").textContent = s.length ? `${s.length} of 6 walks saved` : "No trend yet";
    $("alert-text").textContent = "Your first 5 walks build your baseline. Save more walks, or load the demo timeline."; Plotly.purge("trend-chart"); return;
  }
  const lv = tr.levels.at(-1), simulated = s.some(x => x.source === "simulated");
  box.dataset.level = String(lv);
  $("alert-title").textContent = ["Stable: within your usual range", "Watch: early drift from your baseline", "Check-up advised: persistent change"][lv];
  $("alert-text").textContent = [
    "No persistent change in rhythm, variability or symmetry.",
    "Two of your last four walks drifted from baseline. Keep recording; rest, illness, shoes or a new phone position can cause this.",
    "Three of your last five walks show the same drift. This is not a diagnosis, but it is a good reason to book a neurology or GP check-up and show them the exported trend.",
  ][lv] + (simulated ? " (Simulated demo data.)" : "");
  const x = s.map((_, i) => i + 1), colors = tr.levels.map(l => ["#80d8b4", "#f59e0b", "#f2675a"][l]);
  Plotly.react("trend-chart", [
    { x, y: tr.drift, name: "Drift from my baseline", mode: "lines+markers", line: { color: "#38bdf8", width: 3, shape: "spline" }, marker: { size: 10, color: colors, line: { color: "#0b1e25", width: 2 } } },
    { x, y: s.map(v => v.scores[2]), name: "Change index (0–3)", yaxis: "y2", mode: "lines", line: { color: "#f59e0b", width: 2, dash: "dot" } },
  ], plotLayout({
    xaxis: { title: "Walk #", gridcolor: "#21434d", dtick: 1 }, yaxis: { title: "Drift (robust z)", gridcolor: "#21434d", rangemode: "tozero" },
    yaxis2: { overlaying: "y", side: "right", range: [0, 3], showgrid: false, title: "Index" },
    shapes: [{ type: "rect", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 1.5, fillcolor: "#80d8b4", opacity: .06, line: { width: 0 } },
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: 2, y1: 2, line: { color: "#f2675a", dash: "dash", width: 1 } },
      { type: "rect", x0: .5, x1: 5.5, y0: 0, y1: 1, yref: "paper", fillcolor: "#ffffff", opacity: .04, line: { width: 0 } }],
    annotations: [{ x: 3, y: 1, yref: "paper", text: "baseline", showarrow: false, font: { size: 11, color: "#94b3b8" } }],
  }), { responsive: true, displayModeBar: false });
}
$("demo-trend").addEventListener("click", async () => {
  // Simulated: 7 weeks around the healthy cohort median, then a gradual shift toward the mild-stage profile.
  const h = profileVector("healthy_baseline"), m = profileVector("mild_stage_pd"), mod = profileVector("moderate_stage_pd");
  let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - .5; };
  const bios = Array.from({ length: 16 }, (_, w) => {
    const a = w < 7 ? 0 : Math.min(1.6, (w - 6) / 6);
    return h.map((v, i) => { const target = a <= 1 ? v + (m[i] - v) * a : m[i] + (mod[i] - m[i]) * (a - 1); return target * (1 + 0.05 * rnd()); });
  });
  const scores = await scoreBiomarkers(bios);
  const now = Date.now();
  store(bios.map((bio, i) => ({ bio, scores: scores[i], source: "simulated", date: new Date(now - (15 - i) * 7 * 864e5).toISOString() })));
  drawTrend();
});
$("export").addEventListener("click", () => {
  const s = load(), tr = computeTrend(s) || { drift: [], levels: [] };
  const head = ["date", "source", ...FEATURES.map(f => f[0]), "pd_pattern", "cognitive_load_pattern", "change_index", "drift", "alert_level"];
  const rows = s.map((v, i) => [v.date, v.source, ...v.bio.map(x => x.toFixed(5)), ...v.scores.map(x => x.toFixed(4)), tr.drift[i]?.toFixed(3) ?? "", tr.levels[i] ?? ""]);
  const csv = [head, ...rows].map(r => r.join(",")).join("\r\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "neurogait_trend.csv"; a.click();
});

/* ---------- dual-task ---------- */
function drawDualTask() {
  const c = state.suite.cognitive_dualtask_mci_proxy.dual_task_cost_summary;
  const traces = [
    { x: ["Stride-time variability", "Phase coordination"], y: [c.stride_cv_surge_pct_control_median, c.pci_dyscoordination_surge_pct_control_median], name: "Controls (median)", type: "bar", marker: { color: "#80d8b4" } },
    { x: ["Stride-time variability", "Phase coordination"], y: [c.stride_cv_surge_pct_neuro_median, c.pci_dyscoordination_surge_pct_neuro_median], name: "Parkinson's (median)", type: "bar", marker: { color: "#f59e0b" } },
  ];
  if (state.dt.single && state.dt.dual) {
    const s = state.dt.single, d = state.dt.dual;
    traces.push({ x: ["Stride-time variability", "Phase coordination"], y: [100 * (d[1] - s[1]) / s[1], 100 * (d[7] - s[7]) / s[7]], name: "You", type: "bar", marker: { color: "#38bdf8" } });
  }
  Plotly.react("dt-chart", traces, plotLayout({ barmode: "group", yaxis: { title: "Change under mental load (%)", gridcolor: "#21434d", zeroline: true, zerolinecolor: "#3b6470" } }), { responsive: true, displayModeBar: false });
  if (state.dt.single && state.dt.dual) {
    const cost = 100 * (state.dt.dual[1] - state.dt.single[1]) / state.dt.single[1];
    stats($("dt-result"), [[cost.toFixed(0) + "%", "Your stride-variability dual-task cost"], [c.stride_cv_surge_pct_control_median.toFixed(0) + "%", "Control median"], [c.stride_cv_surge_pct_neuro_median.toFixed(0) + "%", "Parkinson's median"]]);
  }
}
for (const [btn, key] of [["dt-single", "single"], ["dt-dual", "dual"]]) $(btn).addEventListener("click", async () => {
  $(btn).disabled = true;
  try { const g = gaitBiomarkers(await recordWalk(30), fill12()); state.dt[key] = g.measured; $("rec-status").textContent = ""; drawDualTask(); $(btn).textContent = "✓ " + $(btn).textContent.replace(/^✓ /, ""); }
  catch (err) { stats($("dt-result"), [["!", err.message]]); }
  finally { $(btn).disabled = false; }
});
$("dt-demo").addEventListener("click", () => { state.dt.single = profileVector("healthy_baseline"); state.dt.dual = profileVector("cognitive_dualtask_mci_proxy"); drawDualTask(); });

/* ---------- evidence tabs ---------- */
document.querySelectorAll(".ng-tabs button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".ng-tabs button").forEach(x => x.classList.toggle("active", x === b));
  document.querySelectorAll(".ng-tab").forEach(t => { t.hidden = t.id !== b.dataset.tab; });
  window.dispatchEvent(new Event("resize"));
}));
function fogModels() {
  const m = { ...state.fogData.models };
  if (state.transformer?.models?.transformer) m.patch_transformer = { name: "Patch transformer (5.9k params)", ...state.transformer.models.transformer };
  return m;
}
const FOG_NAMES = { logistic: "Logistic regression", extra_trees: "Extra Trees (24 features)" };
function drawFog() {
  const v = fogModels()[$("fog-model").value];
  stats($("fog-metrics"), [[`${v.warned_onsets} / ${v.evaluable_onsets}`, "Freeze events warned in time"], [num(v.false_alerts_per_minute), "False alerts per minute"], [v.lead_median_seconds == null ? "—" : num(v.lead_median_seconds) + " s", "Median warning lead"], [pct(v.window_average_precision), `Window AP (base rate ${pct(v.window_positive_rate)})`]]);
}
function buildEvidence() {
  const fm = fogModels(), sel = $("fog-model");
  sel.replaceChildren(...Object.entries(fm).map(([k, v]) => new Option(v.name || FOG_NAMES[k] || k, k)));
  sel.value = fm.neuro_fog_ensemble ? "neuro_fog_ensemble" : "extra_trees"; sel.onchange = drawFog; drawFog();
  table($("fog-table"), ["Model", "Warned", "Recall", "False alerts/min", "Median lead", "Window AP", "AUROC"], Object.entries(fm).map(([k, v]) => [v.name || FOG_NAMES[k] || k, `${v.warned_onsets}/${v.evaluable_onsets}`, pct(v.event_recall_evaluable), num(v.false_alerts_per_minute), v.lead_median_seconds == null ? "—" : num(v.lead_median_seconds) + " s", pct(v.window_average_precision), num(v.window_roc_auc, 3)]));

  const g = state.suite.gaitpdb_parkinsons, oop = g.out_of_protocol_models, cv = g.subject_cv5_models, best = oop.neuro_gait_ensemble;
  stats($("pd-metrics"), [[g.evaluable_subjects, "People analysed"], [`${g.known_parkinsons} / ${g.controls}`, "Diagnosed / control"], [num(oop.extra_trees.macro_study_auroc, 3), "Best out-of-protocol AUROC"], [num(cv.random_forest.auroc, 3), "Best 5-fold subject AUROC"]]);
  table($("pd-table"), ["Model", "Out-of-protocol AUROC", "Balanced acc.", "5-fold AUROC (95% CI)"], Object.keys(oop).map(k => [oop[k].name, num(oop[k].macro_study_auroc, 3), pct(oop[k].balanced_accuracy), cv[k] ? `${num(cv[k].auroc, 3)} (${num(cv[k].auroc_ci95[0], 2)}–${num(cv[k].auroc_ci95[1], 2)})` : "—"]));
  table($("stage-table"), ["Hoehn & Yahr stage", "Cases", "Detected", "Sensitivity (95% CI)"], best.stage_audit.map(s => [s.hoehn_yahr.toFixed(1), s.cases, s.predicted_positive, `${pct(s.sensitivity)} (${pct(s.wilson_ci[0])}–${pct(s.wilson_ci[1])})`]));

  const d = state.suite.cognitive_dualtask_mci_proxy, c = d.dual_task_cost_summary, e = state.engine.evaluation;
  stats($("dt-metrics"), [[`+${c.stride_cv_surge_pct_neuro_median.toFixed(0)}%`, "Stride variability under load · Parkinson's"], [`+${c.stride_cv_surge_pct_control_median.toFixed(0)}%`, "Stride variability under load · controls"], [num(e.cognitive_load_cv5_auroc, 3), "Engine: detect load state (5-fold AUROC)"], [`${d.paired_subjects} (${d.healthy_controls} controls)`, "People with both walks"]]);

  const n = state.suite.gaitndd_multidisease;
  stats($("ndd-metrics"), [[num(n.auroc, 3), "AUROC disease vs control"], [pct(n.balanced_accuracy), "Balanced accuracy"], [`${n.neurodegenerative_cases} / ${n.healthy_controls}`, "Cases / controls"]]);
  table($("ndd-table"), ["Condition", "Cases", "Detected", "Sensitivity"], Object.entries(n.subgroup_sensitivity).map(([k, v]) => [k, v.cases, v.detected, pct(v.sensitivity)]));

  table($("har-table"), ["Model", "Accuracy", "Macro F1", "Input"], Object.values(state.har.models).map(m => [m.name, pct(m.accuracy), pct(m.f1_macro), m.input_type]));
}

/* ---------- install / boot ---------- */
let deferred;
window.addEventListener("beforeinstallprompt", e => { e.preventDefault(); deferred = e; $("install").hidden = false; });
$("install").addEventListener("click", async () => { if (deferred) { deferred.prompt(); deferred = null; $("install").hidden = true; } });
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});

try {
  [state.engine, state.suite, state.fogData, state.har] = await Promise.all([json("data/biomarker-engine.json"), json("data/neuro-stages-sota.json"), json("data/gait-warning.json"), json("data/experiment.json")]);
  state.transformer = await json("data/gait-transformer.json").catch(() => null);
  await new Promise(r => (window.Plotly ? r() : addEventListener("load", r)));
  buildEvidence(); drawTrend(); drawDualTask();
} catch (err) {
  $("rec-status").textContent = "Could not load model data: " + err.message + ". Serve the folder with a local web server.";
}
