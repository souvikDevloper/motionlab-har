"""Browser risk engine for NeuroGait, trained only on features a single body-worn IMU can measure.

Inputs (6, in this order): stride frequency (Hz), stride-time CV, stride-time IQR/median,
step/swing-time CV, left/right asymmetry, phase coordination index (fraction).

Heads, all trained on recorded labels (no hand-made targets):
  pd_pattern      P(recording resembles the diagnosed-Parkinson's group)  GaitPDB _01, 165 people
  cognitive_load  P(recording resembles walking under serial-7 load)      GaitPDB Ga _01 vs _10, 27 people
  stage_index     regression on recorded Hoehn & Yahr (controls = 0)      GaitPDB _01, 165 people

Evaluation uses subject-grouped 5-fold CV (a person's normal and dual-task walks stay in one fold)
and a strict out-of-protocol holdout for the PD head. Output JSON: data/biomarker-engine.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn

from train_neuro_stages import extract_plantar_68_features

IDX = [0, 1, 2, 3, 6, 7]  # positions inside the 12-feature universal vector
NAMES = ["cadence_hz", "stride_cv", "stride_iqr_ratio", "step_cv", "bilateral_asymmetry", "pci_norm"]


class Engine(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32).view(1, -1))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32).view(1, -1))
        self.body = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Dropout(0.2))
        self.cls = nn.Linear(16, 2)
        self.stage = nn.Linear(16, 1)

    def forward_logits(self, biomarkers):
        z = torch.clamp((biomarkers - self.mu) / self.sd, -4.0, 4.0)
        h = self.body(z)
        return self.cls(h), 3.0 * torch.sigmoid(self.stage(h))

    def forward(self, biomarkers):
        cls_logits, stg = self.forward_logits(biomarkers)
        return torch.cat([torch.sigmoid(cls_logits), stg], dim=-1)


def fit(x, y_pd, m_pd, y_cog, m_cog, y_stage, seed=0, epochs=400):
    torch.manual_seed(seed)
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-4)
    net = Engine(mu, sd)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.05)
    X = torch.tensor(x, dtype=torch.float32)
    tp, mp = torch.tensor(y_pd, dtype=torch.float32), torch.tensor(m_pd, dtype=torch.float32)
    tc, mc = torch.tensor(y_cog, dtype=torch.float32), torch.tensor(m_cog, dtype=torch.float32)
    ts = torch.tensor(y_stage, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        cls_logits, stg = net.forward_logits(X)
        lp = (bce(cls_logits[:, 0], tp * 0.9 + 0.05) * mp).sum() / mp.sum().clamp(min=1.0)
        lc = (bce(cls_logits[:, 1], tc * 0.9 + 0.05) * mc).sum() / mc.sum().clamp(min=1.0) if mc.sum() > 0 else 0.0
        ls = (((stg[:, 0] - ts) / 3.0) ** 2 * mp).sum() / mp.sum().clamp(min=1.0)
        (lp + lc + ls).backward(); opt.step()
    return net.eval()


def main():
    repo = Path(__file__).resolve().parents[1]
    root = repo / ".local" / "gaitpdb"
    with (root / "demographics.txt").open(encoding="utf-8", errors="replace") as f:
        demo = {r["ID"]: r for r in csv.DictReader(f, delimiter="\t") if r.get("Group") in {"1", "2"}}
    rows = []  # (subject, study, features6, is_pd, stage, cog_label or -1, use_for_pd)
    for sid, r in sorted(demo.items()):
        is_pd = int(r["Group"] == "1")
        hy = float(r["HoehnYahr"]) if r.get("HoehnYahr") not in (None, "", "NaN") else 0.0
        for trial, cog in (("01", 0), ("10", 1)):
            p = root / f"{sid}_{trial}.txt"
            if not p.exists():
                continue
            try:
                _, u12 = extract_plantar_68_features(np.loadtxt(p))
            except ValueError:
                continue
            rows.append((sid, r["Study"], u12[IDX], is_pd, hy if is_pd else 0.0, cog, trial == "01"))
    sid = np.array([r[0] for r in rows]); study = np.array([r[1] for r in rows])
    x = np.stack([r[2] for r in rows]).astype(np.float32)
    y_pd = np.array([r[3] for r in rows], float); stage = np.array([r[4] for r in rows], float)
    base = np.array([r[6] for r in rows])
    has_pair = {s for s in sid[~base]}
    in_cog = np.array([s in has_pair and s.startswith("Ga") for s in sid])
    y_cog = np.array([r[5] for r in rows], float)
    m_pd = base.astype(float); m_cog = in_cog.astype(float)
    print(f"{base.sum()} baseline walks, {int(in_cog.sum())} trials in the cognitive-load set")

    # Subject-grouped 5-fold CV
    oof = np.full((len(x), 3), np.nan)
    for tr, te in GroupKFold(5).split(x, groups=sid):
        net = fit(x[tr], y_pd[tr], m_pd[tr], y_cog[tr], m_cog[tr], stage[tr])
        with torch.no_grad():
            oof[te] = net(torch.tensor(x[te])).numpy()
    b, c = base, in_cog
    pd_auc = roc_auc_score(y_pd[b], oof[b, 0]); pd_acc = accuracy_score(y_pd[b], oof[b, 0] >= 0.5)
    cog_auc = roc_auc_score(y_cog[c], oof[c, 1]); cog_acc = accuracy_score(y_cog[c], oof[c, 1] >= 0.5)
    mae = mean_absolute_error(stage[b], oof[b, 2])
    stage_means = {str(h): float(oof[b & (stage == h), 2].mean()) for h in sorted(set(stage[b]))}
    # Strict out-of-protocol PD head
    oop = np.zeros(len(x))
    for s in sorted(set(study)):
        tr = study != s
        net = fit(x[tr], y_pd[tr], m_pd[tr], y_cog[tr], m_cog[tr] * (m_cog[tr].sum() > 0), stage[tr])
        with torch.no_grad():
            oop[~tr] = net(torch.tensor(x[~tr])).numpy()[:, 0]
    oop_auc = float(np.mean([roc_auc_score(y_pd[b & (study == s)], oop[b & (study == s)]) for s in sorted(set(study))]))
    print(f"PD head  CV AUROC={pd_auc:.3f} acc={pd_acc:.3f} | out-of-protocol AUROC={oop_auc:.3f}")
    print(f"Cognitive-load head CV AUROC={cog_auc:.3f} acc={cog_acc:.3f}")
    print(f"Stage index CV MAE={mae:.2f}; mean predicted index by recorded stage: {stage_means}")

    net = fit(x, y_pd, m_pd, y_cog, m_cog, stage)
    path = repo / "models" / "neuro_gait_biomarker.onnx"
    torch.onnx.export(net, torch.zeros(1, 6), str(path), input_names=["biomarkers"], output_names=["risk_scores"],
                      dynamic_axes={"biomarkers": {0: "batch"}, "risk_scores": {0: "batch"}}, opset_version=17, dynamo=False)
    m = onnx.load(str(path)); onnx.checker.check_model(m); onnx.save_model(m, str(path), save_as_external_data=False)
    sess = ort.InferenceSession(str(path))
    with torch.no_grad():
        err = float(np.abs(sess.run(None, {"biomarkers": x[:20]})[0] - net(torch.tensor(x[:20])).numpy()).max())
    ctrl = x[b & (y_pd == 0)]
    profiles = {
        "healthy_baseline": np.median(ctrl, 0),
        "mild_stage_pd": np.median(x[b & (stage == 2.0)], 0),
        "moderate_stage_pd": np.median(x[b & (stage == 3.0)], 0),
        "cognitive_dualtask_mci_proxy": np.median(x[c & (y_cog == 1)], 0),
    }
    with torch.no_grad():
        prof_out = {k: [round(float(t), 3) for t in net(torch.tensor(v[None], dtype=torch.float32)).numpy()[0]] for k, v in profiles.items()}
    print("Profile outputs [pd, cognitive_load, stage]:", prof_out)
    out = {
        "onnx_model": "models/neuro_gait_biomarker.onnx", "size_kib": round(path.stat().st_size / 1024, 2), "max_abs_error": err,
        "inputs": NAMES, "outputs": ["pd_pattern", "cognitive_load_pattern", "stage_index"],
        "training_walks": int(base.sum()), "cognitive_trials": int(in_cog.sum()),
        "evaluation": {"pd_cv5_auroc": pd_auc, "pd_cv5_accuracy": pd_acc, "pd_out_of_protocol_auroc": oop_auc,
                       "cognitive_load_cv5_auroc": cog_auc, "cognitive_load_cv5_accuracy": cog_acc,
                       "stage_index_cv5_mae": mae, "stage_index_mean_by_recorded_stage": stage_means},
        "healthy_reference": {"median": np.median(ctrl, 0).tolist(), "p90": np.percentile(ctrl, 90, 0).tolist()},
        "clinical_profiles": {k: [round(float(t), 5) for t in v] for k, v in profiles.items()},
        "profile_outputs": prof_out,
        "note": "Trained on insole-derived timing features from people already diagnosed and controls. Not validated on phone sensors or before diagnosis.",
    }
    (repo / "data" / "biomarker-engine.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
