"""Causal, subject-held-out Daphnet benchmark. Not a clinical alert system."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import hashlib
import re
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HZ, WINDOW, STEP, HORIZON, REFRACTORY = 64, 128, 16, 128, 128
BUDGET = 1.0  # validation target: false alerts per eligible at-risk minute
MIN_LEAD = 32  # 0.5 seconds to limit boundary ambiguity
HANN = np.hanning(WINDOW)
FREQ = np.fft.rfftfreq(WINDOW, 1 / HZ)
ARCHIVE = "https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip"

def transform(x):
    # One ankle, one thigh, one trunk, each with 3 axes. Use magnitudes to
    # remove dependence on rigid rotation within each device, not placement.
    mag = np.linalg.norm(x.reshape(len(x), 3, 3), axis=2) / 1000
    z = mag - mag.mean(axis=0)
    freq = FREQ
    ps = abs(np.fft.rfft(z * HANN[:, None], axis=0)) ** 2
    bands = [ps[(freq >= lo) & (freq < hi)].sum(axis=0) for lo, hi in ((.5,3),(3,8),(8,16))]
    return np.r_[mag.mean(0), z.std(0), np.abs(np.diff(mag, axis=0)).mean(0),
                 np.log1p(np.r_[*bands]), np.log((bands[1] + .01) / (bands[0] + .01)),
                 z[-len(z)//2:].std(0) - z[:len(z)//2].std(0)]

def recording(a, name):
    if a.ndim != 2 or a.shape[1] != 11 or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected 11 finite columns")
    t, y = a[:, 0], a[:, -1]
    if not np.isin(y, (0, 1, 2)).all() or (np.diff(t) <= 0).any():
        raise ValueError(f"{name}: invalid labels or timestamp order")
    # Daphnet stores integer milliseconds. Use documented per-file 64 Hz,
    # not wall-clock dates, and mark any discontinuities in a candidate span.
    onsets = np.flatnonzero((y[1:] == 2) & (y[:-1] == 1)) + 1
    feats, cuts, events = [], [], []
    for k in range(WINDOW, len(a) - HORIZON, STEP):
        if (y[k-WINDOW:k] != 1).any():
            continue
        # Exclude gaps in the observed history; censor labels at a gap or
        # experiment boundary, without dropping an earlier observable event.
        if (np.diff(t[k-WINDOW:k+1]) > 25).any():
            continue
        future = y[k:k+HORIZON+1]
        j = np.searchsorted(onsets, k)
        event = onsets[j] if j < len(onsets) else len(a) + HORIZON
        first_zero = np.flatnonzero(future == 0)
        first_gap = np.flatnonzero(np.diff(t[k:k+HORIZON+1]) > 25)
        censored = min(first_zero[0] if len(first_zero) else HORIZON + 1,
                       first_gap[0] + 1 if len(first_gap) else HORIZON + 1)
        lead = event - k
        if (lead > HORIZON and censored <= HORIZON) or (lead <= HORIZON and lead >= censored):
            continue
        # Too-late alerts are not early detections; retain them in evaluation
        # and count resulting alerts as false for this warning policy.
        feats.append(transform(a[k-WINDOW:k, 1:10]))
        cuts.append(k)
        events.append(int(event) if MIN_LEAD <= lead <= HORIZON else -1)
    return {"name": name, "subject": name[:3], "x":np.asarray(feats).reshape(-1, 24),
            "cut":np.asarray(cuts, dtype=int), "hit":np.asarray(events, dtype=int), "all":len(onsets)}

def fitted(name, train):
    if name not in {"logistic", "extra_trees"}:
        raise ValueError(f"unknown model: {name}")
    x = np.concatenate([r["x"] for r in train])
    y = np.concatenate([r["hit"] >= 0 for r in train])
    if len(np.unique(y)) != 2:
        raise ValueError("training split has only one class")
    model = (make_pipeline(StandardScaler(), LogisticRegression(C=.3, class_weight="balanced", max_iter=1000))
             if name == "logistic" else ExtraTreesClassifier(n_estimators=48, max_depth=7,
             min_samples_leaf=24, class_weight="balanced", random_state=73, n_jobs=2))
    return model.fit(x, y)

def predictions(model, runs):
    return [(r, model.predict_proba(r["x"])[:,1] if len(r["cut"]) else np.empty(0)) for r in runs]

def alerts(pred, threshold):
    total = defaultdict(int)
    leads = []
    for r, scores in pred:
        seen, last = set(), -REFRACTORY
        unique = set(r["hit"]) - {-1}
        total["annotated_onsets"] += r["all"]
        total["evaluable_onsets"] += len(unique)
        total["evaluated_windows"] += len(scores)
        for i in np.flatnonzero(scores >= threshold):
            k, hit = int(r["cut"][i]), int(r["hit"][i])
            if k-last < REFRACTORY:
                continue
            last = k
            if hit >= 0 and hit not in seen:
                seen.add(hit)
                leads.append((hit-k)/HZ)
                total["warned_onsets"] += 1
            elif hit < 0:
                total["false_alerts"] += 1
            else:
                total["duplicate_alerts"] += 1
    for key in ("annotated_onsets","evaluable_onsets","evaluated_windows","warned_onsets","false_alerts","duplicate_alerts"):
        total.setdefault(key,0)
    return dict(total), leads

def summarize(count, leads):
    minutes = count["evaluated_windows"] * STEP / HZ / 60
    return {**count, "eligible_minutes":minutes, "false_alerts_per_minute":count["false_alerts"]/minutes if minutes else None,
            "event_recall_evaluable":count["warned_onsets"]/count["evaluable_onsets"] if count["evaluable_onsets"] else None,
            "event_recall_all":count["warned_onsets"]/count["annotated_onsets"] if count["annotated_onsets"] else None,
            "lead_median_seconds":float(np.median(leads)) if leads else None}

def choose(pred):
    # Threshold selection uses only out-of-fold predictions from outer TRAIN subjects.
    options = np.r_[1.01, np.linspace(.05,1,39)]
    best, choice = (-1, -float("inf"), 0), 1.01
    for h in options:
        count, lead = alerts(pred, h)
        s = summarize(count, lead)
        if s["false_alerts_per_minute"] is None or s["false_alerts_per_minute"] > BUDGET:
            continue
        key = (count["warned_onsets"],-s["false_alerts_per_minute"], h)
        if key > best:
            best, choice = key, h
    return float(choice)

def evaluate(runs, model_name):
    people = sorted({r["subject"] for r in runs})
    counts, leads, fold_reports, ys, ps = defaultdict(int), [], [], [], []
    for test in people:
        train = [r for r in runs if r["subject"] != test]
        valid = []
        for v in people:
            if v == test:
                continue
            valid.extend(predictions(fitted(model_name,[r for r in train if r["subject"] != v]),[r for r in train if r["subject"] == v]))
        h = choose(valid)
        pred = predictions(fitted(model_name, train), [r for r in runs if r["subject"] == test])
        c, lead = alerts(pred,h)
        ys.extend([r["hit"] >= 0 for r, _ in pred]); ps.extend([p for _, p in pred])
        leads.extend(lead)
        for k, val in c.items():
            counts[k] += val
        fold_reports.append({"fold":len(fold_reports)+1,"threshold":h,**summarize(c,lead)})
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {**summarize(counts,leads),"window_average_precision":float(average_precision_score(y,p)),
            "window_roc_auc":float(roc_auc_score(y,p)),"window_positive_rate":float(y.mean()), "folds":fold_reports}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--archive",type=Path,help="Optional original archive for SHA256")
    opt = p.parse_args()
    records = [f for f in sorted(opt.dataset.rglob("S*R*.txt")) if re.fullmatch(r"S\d{2}R\d{2}",f.stem)]
    if len(records)!=17 or len({f.stem[:3] for f in records})!=10:
        p.error("expected all 17 unique official recordings from 10 participants")
    runs = [recording(np.loadtxt(f),f.stem) for f in records]
    if len({r["name"] for r in runs}) != 17:
        p.error("duplicate Daphnet recording names")
    digest = None
    if opt.archive:
        with opt.archive.open("rb") as archive:
            digest = hashlib.file_digest(archive,"sha256").hexdigest()
    out = {"task":"Retrospective pre-onset warning of annotated freezing-of-gait events in people with Parkinson's",
           "dataset":"UCI Daphnet Freezing of Gait","source":ARCHIVE,
           "archive_sha256":digest,
           "participants":10,"recordings":17, "window_seconds":2,"minimum_lead_seconds":.5,
           "maximum_lead_seconds":2, "step_seconds":.25, "validation_false_alert_budget_per_minute":BUDGET,
           "models":{m:evaluate(runs,m) for m in ("logistic","extra_trees")}}
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({m:{k:v for k,v in res.items() if k!="folds"} for m,res in out["models"].items()},indent=2))

if __name__ == "__main__":
    main()
