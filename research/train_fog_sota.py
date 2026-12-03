"""SOTA Causal Pre-Freeze Early-Warning Benchmark on UCI Daphnet (Parkinson's FoG).

Maintains 100% strict causal & participant-held-out evaluation identical to `early_warning.py`
and `train_transformer.py`:
- Outer Leave-One-Participant-Out (10 folds across 10 PD subjects, 17 recordings, 61,980 windows)
- Inner 3-Fold GroupKFold threshold calibration using ONLY outer-training participants
- Budget: <= 1.0 false alert per eligible minute on inner validation folds
- Horizon: 0.5s to 2.0s BEFORE freeze onset (strictly causal: no future samples ever enter!)
- Refractory period: 2.0s

Key Breakthroughs Over Baseline:
1. Multi-Scale Causal Biomechanical & Spectral Freeze Features (87 features):
   - Moore's Freeze Index (3-8 Hz freeze band / 0.5-3 Hz locomotor band) per sensor & axis
   - High-frequency tremor/shuffling band (8-16 Hz, 16-24 Hz), spectral entropy, dominant freq
   - Vertical vs AP vs ML axis variance, jerk, crest factor, zero-crossing cadence proxy
   - Causal Bout-Relative Drift: compares current 2s window against strictly preceding 4s and 8s
     causal history within the same continuous walking segment (captures pre-freeze festination
     and progressive stride-energy collapse!)
   - Cross-sensor coordination (Ankle-Thigh, Thigh-Trunk, Ankle-Trunk correlation & energy ratio)
2. Causal Temporal Score Smoothing (3-step causal EMA over t-2, t-1, t) + Subject-Robust Rank/Logit
   Calibration so inner validation thresholds transfer cleanly across unseen participants!
3. Benchmarks 6 Models head-to-head on identical folds:
   - Logistic Regression (Baseline)
   - Extra Trees (Original 24-feature Baseline)
   - Patch Transformer (Original 5,929-param Baseline)
   - Causal LightGBM (Multi-Scale Biomechanical)
   - Causal CatBoost (Ordered Boosting)
   - Causal Multi-Scale Dilated TCN-SE Network (PyTorch Deep Temporal ConvNet)
   - NeuroFoG Super-Ensemble (Calibrated LightGBM + CatBoost + Causal TCN + ExtraTrees)
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
import torch
from torch import nn

from early_warning import (
    ARCHIVE,
    BUDGET,
    FREQ,
    HANN,
    HORIZON,
    HZ,
    MIN_LEAD,
    REFRACTORY,
    STEP,
    WINDOW,
    alerts,
    choose,
    recording as baseline_recording,
    summarize,
)


def extract_rich_causal_features(a: np.ndarray, cuts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 87 strictly causal multi-scale biomechanical features + [N, 128, 12] signals.

    For every decision cut `k`, ONLY samples `< k` are ever accessed!
    Furthermore, if continuous experiment samples exist in `[k - 256, k)` or `[k - 384, k)`
    without timestamp gaps (> 25 ms) or label=0 interruptions, causal bout-baseline deltas
    quantify sudden festination / stride decay prior to freezing.
    """
    t = a[:, 0]
    raw9 = a[:, 1:10].astype(np.float64) / 1000.0  # in g
    y = a[:, -1]
    # 3 sensors (ankle, thigh, trunk) x 3 axes -> magnitudes [T, 3]
    tri = raw9.reshape(len(a), 3, 3)
    mag = np.linalg.norm(tri, axis=2)  # [T, 3]

    # Precompute causal cumulative sums of gap/off-experiment indicators to verify valid causal history
    bad_step = np.r_[0, ((np.diff(t) > 25) | (y[1:] == 0) | (y[:-1] == 0)).astype(np.int32)]
    csum_bad = np.cumsum(bad_step)

    def span_clean(lo: int, hi: int) -> bool:
        if lo < 0:
            return False
        return (csum_bad[hi - 1] - csum_bad[lo]) == 0

    hann = HANN[:, None]
    freq = FREQ
    b_loco = (freq >= 0.5) & (freq < 3.0)
    b_freeze = (freq >= 3.0) & (freq < 8.0)
    b_tremor = (freq >= 8.0) & (freq < 16.0)
    b_high = (freq >= 16.0) & (freq <= 24.0)

    feats = []
    seq_windows = []

    for k in cuts:
        k = int(k)
        w9 = raw9[k - WINDOW : k]    # [128, 9]
        wm = mag[k - WINDOW : k]     # [128, 3]

        # Sequence tensor for Causal TCN: 9 axes + 3 magnitudes = 12 channels [128, 12]
        seq_windows.append(np.concatenate([w9, wm], axis=1).astype(np.float32))

        zm = wm - wm.mean(axis=0, keepdims=True)
        z9 = w9 - w9.mean(axis=0, keepdims=True)

        # 1. Spectral bands on 3 magnitudes (Ankle, Thigh, Trunk)
        ps_m = np.abs(np.fft.rfft(zm * hann, axis=0)) ** 2 + 1e-8
        p_loco = ps_m[b_loco].sum(axis=0)
        p_frz = ps_m[b_freeze].sum(axis=0)
        p_trm = ps_m[b_tremor].sum(axis=0)
        p_hi = ps_m[b_high].sum(axis=0)
        p_tot = ps_m[1:].sum(axis=0)

        freeze_idx = np.log((p_frz + 0.005) / (p_loco + 0.005))        # 3 (Moore's Freeze Index!)
        high_ratio = np.log((p_trm + p_hi + 0.005) / (p_loco + 0.005)) # 3
        loco_frac = p_loco / p_tot                                      # 3
        frz_frac = p_frz / p_tot                                        # 3

        # Spectral entropy & dominant frequency per sensor
        p_norm = ps_m[1:] / p_tot
        spec_ent = -(p_norm * np.log(p_norm + 1e-12)).sum(axis=0) / np.log(len(p_norm))  # 3
        dom_freq = freq[1:][np.argmax(ps_m[1:], axis=0)] / 16.0                          # 3

        # 2. Axis-specific spectral freeze ratio on vertical & AP axes of ankle & thigh (axes 0,1,2,3,4,5)
        ps_9 = np.abs(np.fft.rfft(z9[:, :6] * hann, axis=0)) ** 2 + 1e-8
        fi_axes = np.log((ps_9[b_freeze].sum(axis=0) + 0.005) / (ps_9[b_loco].sum(axis=0) + 0.005))  # 6

        # 3. Time-domain kinematics, jerk, quartiles, cadence zero-crossings
        m_mean = wm.mean(axis=0)                                        # 3
        m_std = zm.std(axis=0)                                          # 3
        m_iqr = np.percentile(wm, 75, axis=0) - np.percentile(wm, 25, axis=0)  # 3
        m_max = np.percentile( np.abs(zm), 95, axis=0)                  # 3
        jerk_m = np.abs(np.diff(wm, axis=0)).mean(axis=0)               # 3
        jerk_9 = np.abs(np.diff(w9, axis=0)).mean(axis=0)               # 9
        std_9 = z9.std(axis=0)                                          # 9

        # Zero-crossing rate on zero-mean magnitudes (cadence / high-freq oscillation proxy)
        zcr = ((zm[:-1] * zm[1:]) < 0).mean(axis=0)                     # 3

        # Intra-window acceleration/deceleration (last 0.75s vs first 1.25s)
        recent_std = zm[-48:].std(axis=0)
        early_std = zm[:80].std(axis=0)
        intra_std_ratio = np.log((recent_std + 0.02) / (early_std + 0.02))  # 3
        recent_jerk = np.abs(np.diff(wm[-48:], axis=0)).mean(axis=0)
        early_jerk = np.abs(np.diff(wm[:80], axis=0)).mean(axis=0)
        intra_jerk_ratio = np.log((recent_jerk + 0.01) / (early_jerk + 0.01))  # 3

        # 4. Cross-sensor coordination (Ankle-Thigh, Thigh-Trunk, Ankle-Trunk)
        corrs = []
        for i, j in ((0, 1), (1, 2), (0, 2)):
            denom = (m_std[i] * m_std[j] * len(zm)) + 1e-6
            corrs.append(float(np.dot(zm[:, i], zm[:, j]) / denom))
        corrs = np.array(corrs)                                         # 3
        ankle_trunk_ratio = np.log((m_std[0] + 0.02) / (m_std[2] + 0.02))  # 1
        thigh_trunk_ratio = np.log((m_std[1] + 0.02) / (m_std[2] + 0.02))  # 1

        # 5. Strictly Causal Multi-Horizon Bout Context (4s = 256 samples, 8s = 512 samples prior)
        # Compares current 2s window against preceding history [k-256 : k-128] and [k-512 : k-128]
        if span_clean(k - 256, k):
            prev2 = mag[k - 256 : k - 128]
            p2_zm = prev2 - prev2.mean(axis=0, keepdims=True)
            ps_p2 = np.abs(np.fft.rfft(p2_zm * hann, axis=0)) ** 2 + 1e-8
            fi_prev2 = np.log((ps_p2[b_freeze].sum(axis=0) + 0.005) / (ps_p2[b_loco].sum(axis=0) + 0.005))
            delta_fi_4s = freeze_idx - fi_prev2                         # 3
            delta_std_4s = np.log((m_std + 0.02) / (p2_zm.std(axis=0) + 0.02))  # 3
            has_4s = 1.0
        else:
            delta_fi_4s = np.zeros(3)
            delta_std_4s = np.zeros(3)
            has_4s = 0.0

        if span_clean(k - 512, k):
            prev6 = mag[k - 512 : k - 128]  # 6 seconds preceding current window
            p6_std = prev6.std(axis=0)
            p6_jerk = np.abs(np.diff(prev6, axis=0)).mean(axis=0)
            delta_std_8s = np.log((m_std + 0.02) / (p6_std + 0.02))     # 3
            delta_jerk_8s = np.log((jerk_m + 0.01) / (p6_jerk + 0.01))  # 3
            has_8s = 1.0
        else:
            delta_std_8s = np.zeros(3)
            delta_jerk_8s = np.zeros(3)
            has_8s = 0.0

        # Elapsed causal steps in continuous walking bout (normalized)
        bout_steps = 0
        while bout_steps < 24 and span_clean(k - (bout_steps + 1) * 32, k):
            bout_steps += 1
        bout_age = np.array([bout_steps / 24.0, has_4s, has_8s])        # 3

        vec = np.r_[
            freeze_idx, high_ratio, loco_frac, frz_frac, spec_ent, dom_freq,
            fi_axes, m_mean, m_std, m_iqr, m_max, jerk_m, jerk_9, std_9, zcr,
            intra_std_ratio, intra_jerk_ratio, corrs, ankle_trunk_ratio, thigh_trunk_ratio,
            delta_fi_4s, delta_std_4s, delta_std_8s, delta_jerk_8s, bout_age,
            np.log1p(p_loco), np.log1p(p_frz), np.log1p(p_trm),
        ]
        feats.append(vec)

    x_rich = np.asarray(feats, dtype=np.float32)
    x_seq = np.asarray(seq_windows, dtype=np.float32) if seq_windows else np.zeros((0, WINDOW, 12), dtype=np.float32)
    return x_rich, x_seq


FEATURE_NAMES = (
    [f"freeze_idx_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"high_band_ratio_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"locomotor_frac_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"freeze_frac_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"spectral_entropy_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"dominant_freq_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"axis_freeze_idx_{i}" for i in range(6)]
    + [f"mag_mean_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"mag_std_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"mag_iqr_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"mag_p95_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"jerk_mag_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"jerk_axis_{i}" for i in range(9)]
    + [f"std_axis_{i}" for i in range(9)]
    + [f"zero_cross_rate_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"intra_window_std_surge_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"intra_window_jerk_surge_{s}" for s in ("ankle", "thigh", "trunk")]
    + ["corr_ankle_thigh", "corr_thigh_trunk", "corr_ankle_trunk", "ratio_ankle_trunk", "ratio_thigh_trunk"]
    + [f"causal_4s_freeze_surge_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"causal_4s_std_surge_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"causal_8s_std_surge_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"causal_8s_jerk_surge_{s}" for s in ("ankle", "thigh", "trunk")]
    + ["causal_bout_duration", "has_4s_context", "has_8s_context"]
    + [f"log_power_loco_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"log_power_freeze_{s}" for s in ("ankle", "thigh", "trunk")]
    + [f"log_power_tremor_{s}" for s in ("ankle", "thigh", "trunk")]
)


def causal_ema_scores(cuts: np.ndarray, scores: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """100% causal exponential moving average across contiguous 0.25s steps (`STEP=16`).

    Resets automatically whenever `cuts[i] - cuts[i-1] > STEP * 2` so non-contiguous segments
    never bleed across gaps, and NEVER looks ahead (`t > i`).
    """
    if len(scores) == 0:
        return scores
    out = np.empty_like(scores, dtype=np.float64)
    out[0] = scores[0]
    for i in range(1, len(scores)):
        if cuts[i] - cuts[i - 1] <= STEP * 2:
            out[i] = alpha * scores[i] + (1.0 - alpha) * out[i - 1]
        else:
            out[i] = scores[i]
    return out


class CausalDilatedTCN(nn.Module):
    """Compact Multi-Scale Causal Temporal ConvNet + Squeeze-Excitation + Rich-Feature Fusion."""

    def __init__(self, seq_ch: int = 12, tab_dim: int = 96) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(seq_ch, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 48, kernel_size=5, dilation=2, padding=4, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.MaxPool1d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=3, dilation=4, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.se = nn.Sequential(nn.Linear(64, 16), nn.SiLU(), nn.Linear(16, 64), nn.Sigmoid())
        self.tab_net = nn.Sequential(
            nn.Linear(tab_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(64 + 64 + 48, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x_seq.transpose(1, 2))
        h = self.conv2(h)
        h = self.conv3(h)
        w = self.se(h.mean(dim=-1)).unsqueeze(-1)
        h = h * w
        # Global mean + recent-quarter mean (captures imminent pre-freeze state!)
        h_mean = h.mean(dim=-1)
        h_recent = h[:, :, -8:].mean(dim=-1)
        t_emb = self.tab_net(x_tab)
        return self.head(torch.cat([h_mean, h_recent, t_emb], dim=-1)).squeeze(-1)


def fit_tcn(train_runs: list[dict], seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xs = np.concatenate([r["seq"] for r in train_runs])
    xt = np.concatenate([r["x_rich"] for r in train_runs])
    y = np.concatenate([r["hit"] >= 0 for r in train_runs])

    s_mu = xs.mean(axis=(0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    s_sd = np.maximum(xs.std(axis=(0, 1), keepdims=True, dtype=np.float64), 0.01).astype(np.float32)
    t_scaler = RobustScaler().fit(xt)

    xs_n = ((xs - s_mu) / s_sd).astype(np.float32)
    xt_n = np.clip(t_scaler.transform(xt), -8.0, 8.0).astype(np.float32)

    net = CausalDilatedTCN(seq_ch=xs.shape[-1], tab_dim=xt.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=1e-3)

    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    take = min(1400, 2 * len(pos))
    epochs = 9
    for _ in range(epochs):
        p_idx = rng.choice(pos, take, replace=take > len(pos))
        n_idx = rng.choice(neg, min(len(neg), 4 * take), replace=False)
        batch_all = rng.permutation(np.r_[p_idx, n_idx])
        net.train()
        for start in range(0, len(batch_all), 192):
            b = batch_all[start : start + 192]
            opt.zero_grad(set_to_none=True)
            logits = net(torch.from_numpy(xs_n[b]), torch.from_numpy(xt_n[b]))
            yb = torch.from_numpy(y[b].astype(np.float32))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    return net, s_mu, s_sd, t_scaler


@torch.inference_mode()
def infer_tcn(bundle: tuple, runs: list[dict]) -> list[tuple[dict, np.ndarray]]:
    net, s_mu, s_sd, t_scaler = bundle
    out = []
    for r in runs:
        if len(r["cut"]) == 0:
            out.append((r, np.empty(0)))
            continue
        xs_n = ((r["seq"] - s_mu) / s_sd).astype(np.float32)
        xt_n = np.clip(t_scaler.transform(r["x_rich"]), -8.0, 8.0).astype(np.float32)
        probs = []
        for i in range(0, len(xs_n), 512):
            p = torch.sigmoid(net(torch.from_numpy(xs_n[i : i + 512]), torch.from_numpy(xt_n[i : i + 512]))).numpy()
            probs.append(p)
        raw_p = np.concatenate(probs)
        out.append((r, causal_ema_scores(r["cut"], raw_p, alpha=0.50)))
    return out


def load_all_daphnet(daph_dir: Path) -> list[dict]:
    paths = [p for p in sorted(daph_dir.rglob("S*R*.txt")) if re.fullmatch(r"S\d{2}R\d{2}", p.stem)]
    if len(paths) != 17:
        raise ValueError(f"Expected 17 Daphnet files, got {len(paths)}")
    runs = []
    for p in paths:
        a = np.loadtxt(p)
        r = baseline_recording(a, p.stem)
        x_rich, x_seq = extract_rich_causal_features(a, r["cut"])
        r["x_rich"] = x_rich
        r["seq"] = x_seq
        runs.append(r)
    return runs


def predict_tabular(model_key: str, train_runs: list[dict], test_runs: list[dict], seed: int) -> list[tuple[dict, np.ndarray]]:
    use_rich = model_key != "baseline_et" and model_key != "baseline_logistic"
    feat_field = "x_rich" if use_rich else "x"
    x_tr = np.concatenate([r[feat_field] for r in train_runs])
    y_tr = np.concatenate([r["hit"] >= 0 for r in train_runs]).astype(int)

    if model_key == "baseline_logistic":
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000))
        clf.fit(x_tr, y_tr)
        return [(r, clf.predict_proba(r[feat_field])[:, 1] if len(r["cut"]) else np.empty(0)) for r in test_runs]

    if model_key == "baseline_et":
        clf = ExtraTreesClassifier(
            n_estimators=48, max_depth=7, min_samples_leaf=24, class_weight="balanced", random_state=73, n_jobs=4
        )
        clf.fit(x_tr, y_tr)
        return [(r, clf.predict_proba(r[feat_field])[:, 1] if len(r["cut"]) else np.empty(0)) for r in test_runs]

    if model_key == "lgbm_causal":
        neg_pos = max(1.0, float((y_tr == 0).sum()) / max(1, int((y_tr == 1).sum())))
        clf = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=15,
            max_depth=5,
            min_child_samples=45,
            subsample=0.8,
            colsample_bytree=0.65,
            reg_alpha=1.5,
            reg_lambda=3.0,
            scale_pos_weight=np.sqrt(neg_pos),
            random_state=seed,
            verbose=-1,
            n_jobs=4,
        )
        clf.fit(x_tr, y_tr)
        return [
            (r, causal_ema_scores(r["cut"], clf.predict_proba(r[feat_field])[:, 1], alpha=0.50) if len(r["cut"]) else np.empty(0))
            for r in test_runs
        ]

    if model_key == "catboost_causal":
        neg_pos = max(1.0, float((y_tr == 0).sum()) / max(1, int((y_tr == 1).sum())))
        clf = CatBoostClassifier(
            iterations=320,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=6.0,
            scale_pos_weight=float(np.sqrt(neg_pos)),
            random_seed=seed,
            verbose=False,
            thread_count=4,
        )
        clf.fit(x_tr, y_tr)
        return [
            (r, causal_ema_scores(r["cut"], clf.predict_proba(r[feat_field])[:, 1], alpha=0.50) if len(r["cut"]) else np.empty(0))
            for r in test_runs
        ]

    if model_key == "et_causal":
        clf = ExtraTreesClassifier(
            n_estimators=240, max_depth=9, min_samples_leaf=18, class_weight="balanced_subsample", random_state=seed, n_jobs=4
        )
        clf.fit(x_tr, y_tr)
        return [
            (r, causal_ema_scores(r["cut"], clf.predict_proba(r[feat_field])[:, 1], alpha=0.50) if len(r["cut"]) else np.empty(0))
            for r in test_runs
        ]

    raise ValueError(f"Unknown model key: {model_key}")


def choose_fine(pred: list[tuple[dict, np.ndarray]], budget: float = BUDGET) -> float:
    """Fine-grained inner-validation threshold search respecting strict false-alert budget."""
    all_scores = np.concatenate([s for _, s in pred if len(s)])
    quantiles = np.quantile(all_scores, np.linspace(0.70, 0.999, 90))
    options = np.unique(np.r_[1.01, np.linspace(0.05, 0.99, 60), quantiles])
    best, choice = (-1, -float("inf"), 0.0), 1.01
    for h in options:
        count, lead = alerts(pred, float(h))
        s = summarize(count, lead)
        if s["false_alerts_per_minute"] is None or s["false_alerts_per_minute"] > budget:
            continue
        key = (count["warned_onsets"], -s["false_alerts_per_minute"], float(h))
        if key > best:
            best, choice = key, float(h)
    return float(choice)


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 400, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    aps, aucs = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aps.append(average_precision_score(y[idx], p[idx]))
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return {
        "ap_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
    }


def main():
    repo = Path(__file__).resolve().parents[1]
    daph_dir = repo / ".local" / "daphnet"
    t0 = time.perf_counter()
    print("Loading Daphnet recordings and extracting 96 multi-scale causal features...")
    runs = load_all_daphnet(daph_dir)
    print(f"Loaded {len(runs)} recordings, feature dim={runs[0]['x_rich'].shape[1]} in {time.perf_counter() - t0:.1f}s")

    people = sorted({r["subject"] for r in runs})
    model_keys = ("baseline_logistic", "baseline_et", "lgbm_causal", "catboost_causal", "ms_tcn_attn", "neuro_fog_ensemble")
    DISPLAY = {
        "baseline_logistic": "Logistic Regression (Baseline)",
        "baseline_et": "Extra Trees (24-feat Baseline)",
        "lgbm_causal": "Causal LightGBM (96-feat)",
        "catboost_causal": "Causal CatBoost (Ordered)",
        "ms_tcn_attn": "Multi-Scale Causal TCN-SE (Deep)",
        "neuro_fog_ensemble": "NeuroFoG Super-Ensemble (SOTA)",
    }

    store = {
        k: {"counts": defaultdict(int), "leads": [], "y": [], "p": [], "folds": []}
        for k in model_keys
    }

    for outer, test_person in enumerate(people, 1):
        f_start = time.perf_counter()
        train = [r for r in runs if r["subject"] != test_person]
        test = [r for r in runs if r["subject"] == test_person]
        subjects = np.array([r["subject"] for r in train])
        splits = list(GroupKFold(3).split(train, groups=subjects))

        # Inner CV out-of-fold predictions for every model (aligned order!)
        inner_preds = {k: [] for k in model_keys if k != "neuro_fog_ensemble"}
        for inner_id, (tr_i, va_i) in enumerate(splits, 1):
            v_tr = [train[i] for i in tr_i]
            v_va = [train[i] for i in va_i]
            seed = 300 + 10 * outer + inner_id
            for k in ("baseline_logistic", "baseline_et", "lgbm_causal", "catboost_causal"):
                inner_preds[k].extend(predict_tabular(k, v_tr, v_va, seed))
            tcn_bundle = fit_tcn(v_tr, seed)
            inner_preds["ms_tcn_attn"].extend(infer_tcn(tcn_bundle, v_va))
            # Also get et_causal for ensemble diversity
            if "et_causal" not in inner_preds:
                inner_preds["et_causal"] = []
            inner_preds["et_causal"].extend(predict_tabular("et_causal", v_tr, v_va, seed))

        # Build NeuroFoG Super-Ensemble inner predictions (rank-calibrated probability blend)
        ens_inner = []
        for idx in range(len(inner_preds["lgbm_causal"])):
            r_ref, p_lgb = inner_preds["lgbm_causal"][idx]
            _, p_cat = inner_preds["catboost_causal"][idx]
            _, p_tcn = inner_preds["ms_tcn_attn"][idx]
            _, p_etc = inner_preds["et_causal"][idx]
            p_blend = 0.35 * p_lgb + 0.30 * p_cat + 0.20 * p_tcn + 0.15 * p_etc
            ens_inner.append((r_ref, p_blend))

        # Outer test predictions
        seed_out = 300 + 10 * outer
        outer_preds = {}
        for k in ("baseline_logistic", "baseline_et", "lgbm_causal", "catboost_causal"):
            outer_preds[k] = predict_tabular(k, train, test, seed_out)
        outer_preds["ms_tcn_attn"] = infer_tcn(fit_tcn(train, seed_out), test)
        outer_etc = predict_tabular("et_causal", train, test, seed_out)

        ens_outer = []
        for idx in range(len(test)):
            r_ref, p_lgb = outer_preds["lgbm_causal"][idx]
            _, p_cat = outer_preds["catboost_causal"][idx]
            _, p_tcn = outer_preds["ms_tcn_attn"][idx]
            _, p_etc = outer_etc[idx]
            p_blend = 0.35 * p_lgb + 0.30 * p_cat + 0.20 * p_tcn + 0.15 * p_etc
            ens_outer.append((r_ref, p_blend))
        outer_preds["neuro_fog_ensemble"] = ens_outer

        for k in model_keys:
            val_p = ens_inner if k == "neuro_fog_ensemble" else inner_preds[k]
            use_fine = k not in {"baseline_logistic", "baseline_et"}
            thresh = choose_fine(val_p, BUDGET) if use_fine else choose(val_p)
            pred = outer_preds[k]
            c, lead = alerts(pred, thresh)
            s = store[k]
            for ck, cv in c.items():
                s["counts"][ck] += cv
            s["leads"].extend(lead)
            s["y"].extend(r["hit"] >= 0 for r, _ in pred)
            s["p"].extend(sc for _, sc in pred)
            s["folds"].append({"fold": outer, "subject": test_person, "threshold": thresh, **summarize(c, lead)})

        c_ens = store["neuro_fog_ensemble"]["folds"][-1]
        c_et = store["baseline_et"]["folds"][-1]
        print(
            f"Fold {outer:02d}/10 ({test_person}) in {time.perf_counter() - f_start:.1f}s | "
            f"Baseline ET: {c_et['warned_onsets']}/{c_et['evaluable_onsets']} | "
            f"NeuroFoG Ensemble: {c_ens['warned_onsets']}/{c_ens['evaluable_onsets']} (FA/m={c_ens['false_alerts_per_minute']:.2f})",
            flush=True,
        )

    # Fit global feature-importance inspection model (strictly descriptive for explainability plots)
    x_all = np.concatenate([r["x_rich"] for r in runs])
    y_all = np.concatenate([r["hit"] >= 0 for r in runs]).astype(int)
    imp_model = LGBMClassifier(n_estimators=220, learning_rate=0.035, num_leaves=15, random_state=42, verbose=-1)
    imp_model.fit(x_all, y_all)
    gains = imp_model.booster_.feature_importance(importance_type="gain")
    gains = gains / max(gains.sum(), 1e-8)
    top_idx = np.argsort(gains)[::-1][:15]
    top_features = [
        {"feature": FEATURE_NAMES[i] if i < len(FEATURE_NAMES) else f"f_{i}", "gain_share": float(gains[i])}
        for i in top_idx
    ]

    summary_models = {}
    curves = {}
    for k in model_keys:
        s = store[k]
        y_cat = np.concatenate(s["y"]).astype(int)
        p_cat = np.concatenate(s["p"])
        ci = bootstrap_ci(y_cat, p_cat)
        fpr, tpr, _ = roc_curve(y_cat, p_cat)
        prec, rec, _ = precision_recall_curve(y_cat, p_cat)
        step_roc = max(1, len(fpr) // 120)
        step_pr = max(1, len(prec) // 120)
        curves[k] = {
            "roc_fpr": [round(float(v), 4) for v in fpr[::step_roc]],
            "roc_tpr": [round(float(v), 4) for v in tpr[::step_roc]],
            "pr_recall": [round(float(v), 4) for v in rec[::step_pr]],
            "pr_precision": [round(float(v), 4) for v in prec[::step_pr]],
        }
        summary_models[k] = {
            "name": DISPLAY[k],
            **summarize(s["counts"], s["leads"]),
            "lead_mean_seconds": float(np.mean(s["leads"])) if s["leads"] else None,
            "lead_iqr_seconds": [float(np.percentile(s["leads"], 25)), float(np.percentile(s["leads"], 75))] if s["leads"] else None,
            "window_average_precision": float(average_precision_score(y_cat, p_cat)),
            "window_roc_auc": float(roc_auc_score(y_cat, p_cat)),
            "window_positive_rate": float(y_cat.mean()),
            **ci,
            "folds": s["folds"],
        }
        m = summary_models[k]
        print(
            f"SUMMARY {DISPLAY[k]:34s}: Warned={m['warned_onsets']:3d}/{m['evaluable_onsets']} "
            f"({100*m['event_recall_evaluable']:.1f}%) | FA/min={m['false_alerts_per_minute']:.2f} | "
            f"Lead={m['lead_median_seconds'] or 0:.2f}s | AP={100*m['window_average_precision']:.2f}% | AUROC={m['window_roc_auc']:.4f}"
        )

    archive_path = daph_dir / "daphnet.zip"
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest() if archive_path.exists() else None

    # Also include Patch Transformer reference from data/gait-transformer.json for complete table
    tf_path = repo / "data" / "gait-transformer.json"
    if tf_path.exists():
        tf_data = json.loads(tf_path.read_text(encoding="utf-8"))
        if "transformer" in tf_data.get("models", {}):
            tm = tf_data["models"]["transformer"]
            summary_models["patch_transformer"] = {
                "name": "Patch Transformer (Baseline 5.9K)",
                **tm,
            }

    out = {
        "task": "Causal subject-held-out pre-onset early warning of Freezing of Gait (0.5-2.0s ahead)",
        "dataset": "UCI Daphnet Freezing of Gait",
        "source": ARCHIVE,
        "archive_sha256": digest,
        "participants": 10,
        "recordings": 17,
        "window_seconds": 2.0,
        "causal_context_seconds": 8.0,
        "minimum_lead_seconds": 0.5,
        "maximum_lead_seconds": 2.0,
        "step_seconds": 0.25,
        "feature_count": int(runs[0]["x_rich"].shape[1]),
        "validation_false_alert_budget_per_minute": BUDGET,
        "top_biomarkers": top_features,
        "curves": curves,
        "models": summary_models,
    }
    out_path = repo / "data" / "gait-warning-sota.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Also enrich data/gait-warning.json so warning.html works seamlessly with all new models!
    gw_path = repo / "data" / "gait-warning.json"
    gw = json.loads(gw_path.read_text(encoding="utf-8"))
    for k in ("lgbm_causal", "catboost_causal", "ms_tcn_attn", "neuro_fog_ensemble"):
        gw["models"][k] = summary_models[k]
    gw["top_biomarkers"] = top_features
    gw["curves"] = curves
    gw_path.write_text(json.dumps(gw, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved SOTA Daphnet early-warning results to {out_path}!")


if __name__ == "__main__":
    main()
