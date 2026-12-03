"""Generate 300-DPI dark-theme scientific benchmark charts and animated GIF diagrams
for the NeuroGait Final College Presentation (.pptx) and documentation.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "ppt_assets"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#0B1E25"
CARD = "#122E38"
LINE = "#244B57"
INK = "#ECF6F5"
MUTED = "#98B8BD"
MINT = "#80D8B4"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#F2675A"
VIOLET = "#A78BFA"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": LINE,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#1D3E48",
    "grid.alpha": 0.7,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 11,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)
    ax.grid(True, linestyle="--", linewidth=0.7)


def make_fig1_har():
    exp = json.loads((REPO / "data" / "experiment.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor(BG)

    order = [
        ("cnn", "1D CNN"),
        ("lstm", "LSTM"),
        ("cnn_lstm_aug", "CNN-LSTM + Aug"),
        ("cnn_lstm", "CNN-LSTM"),
        ("se_resbigru", "SE-ResBiGRU-Attn\n(Physics ONNX)"),
        ("random_forest", "Random Forest"),
        ("logistic", "Logistic Reg."),
        ("svm", "RBF SVM"),
        ("stacked_gbm", "Stacked LGBM-SVM\nEnsemble (SOTA)"),
    ]
    names = [lbl for _, lbl in order]
    accs = [exp["models"][k]["accuracy"] * 100 for k, _ in order]
    colors = [CYAN if k in ("se_resbigru", "stacked_gbm") else ("#2E6B78" if i < 4 else "#3B7A6B") for i, (k, _) in enumerate(order)]
    colors[-1] = MINT
    colors[4] = CYAN

    y = np.arange(len(names))
    bars = ax1.barh(y, accs, color=colors, height=0.66, edgecolor="none")
    ax1.set_yticks(y, names, fontsize=9.5)
    ax1.set_xlim(80, 99)
    ax1.set_xlabel("Held-Out Participant Accuracy (%)", fontweight="bold")
    ax1.set_title("Stage 0 Gatekeeper · 9-Model UCI HAR Benchmark", fontsize=12.5, fontweight="bold", pad=10)
    style_ax(ax1)
    for bar, v in zip(bars, accs):
        ax1.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold", color=INK)

    conds = ["clean", "noise_0.1", "noise_0.3", "noise_0.5", "rotation_15", "rotation_30", "missing_10"]
    c_labels = ["Clean", "Noise\n0.1σ", "Noise\n0.3σ", "Noise\n0.5σ", "Rotate\n±15°", "Rotate\n±30°", "Missing\n10%"]
    rob = exp["robustness"]
    series = [
        ("cnn", "1D CNN", "#587D8D", "--"),
        ("cnn_lstm", "CNN-LSTM", VIOLET, "--"),
        ("cnn_lstm_aug", "CNN-LSTM + Aug", AMBER, "-."),
        ("se_resbigru", "SE-ResBiGRU-Attn (New)", MINT, "-"),
    ]
    x = np.arange(len(conds))
    for mk, mlbl, col, ls in series:
        vals = [next(r["f1_macro"] * 100 for r in rob if r["model"] == mk and r["condition"] == c) for c in conds]
        lw = 3.0 if mk == "se_resbigru" else 1.9
        ax2.plot(x, vals, marker="o", markersize=6.5 if mk == "se_resbigru" else 5, linewidth=lw, linestyle=ls, color=col, label=mlbl)
    ax2.set_xticks(x, c_labels, fontsize=9)
    ax2.set_ylim(38, 96)
    ax2.set_ylabel("Macro F1 Score (%)", fontweight="bold")
    ax2.set_title("Sensor Perturbation & 3D Orientation Resilience", fontsize=12.5, fontweight="bold", pad=10)
    style_ax(ax2)
    ax2.legend(frameon=True, facecolor="#0E252D", edgecolor=LINE, fontsize=9, loc="lower left")

    fig.tight_layout(pad=1.8)
    fig.savefig(OUT / "fig1_har_robustness.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig2_gaitpdb():
    ns = json.loads((REPO / "data" / "neuro-stages-sota.json").read_text(encoding="utf-8"))["gaitpdb_parkinsons"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor(BG)

    models = [
        ("Prior Baseline (16-feat)", 0.745, 0.745),
        ("Logistic Reg. (68-feat)", ns["out_of_protocol_models"]["logistic_l2"]["macro_study_auroc"], ns["subject_cv5_models"]["logistic_l2"]["auroc"]),
        ("CatBoost Ordered", ns["out_of_protocol_models"]["catboost"]["macro_study_auroc"], ns["subject_cv5_models"]["catboost"]["auroc"]),
        ("Extra Trees (250)", ns["out_of_protocol_models"]["extra_trees"]["macro_study_auroc"], ns["subject_cv5_models"]["extra_trees"]["auroc"]),
        ("Random Forest (300)", ns["out_of_protocol_models"]["random_forest"]["macro_study_auroc"], ns["subject_cv5_models"]["random_forest"]["auroc"]),
        ("NeuroGait Ensemble", ns["out_of_protocol_models"]["neuro_gait_ensemble"]["macro_study_auroc"], ns["subject_cv5_models"]["neuro_gait_ensemble"]["auroc"]),
    ]
    labels = [m[0] for m in models]
    oop = [m[1] for m in models]
    cv5 = [m[2] for m in models]

    y = np.arange(len(labels))
    h = 0.36
    b1 = ax1.barh(y - h / 2, oop, height=h, color=CYAN, label="Strict Out-of-Hospital Holdout")
    b2 = ax1.barh(y + h / 2, cv5, height=h, color=MINT, label="5-Fold Subject-Held-Out CV")
    ax1.axvline(0.745, color=CORAL, linestyle="--", linewidth=1.3, label="Original Repo Baseline (0.745)")
    ax1.set_yticks(y, labels, fontsize=9.5)
    ax1.set_xlim(0.65, 0.96)
    ax1.set_xlabel("AUROC", fontweight="bold")
    ax1.set_title("Parkinson's Screening · 165 Subjects (PhysioNet GaitPDB)", fontsize=12, fontweight="bold", pad=10)
    style_ax(ax1)
    ax1.legend(frameon=True, facecolor="#0E252D", edgecolor=LINE, fontsize=8.5, loc="lower right")
    for b in b2:
        v = b.get_width()
        ax1.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold", color=MINT)

    # Panel 2: Sensitivity by Hoehn & Yahr Motor Stage (Baseline vs Upgraded LightGBM/Ensemble)
    stages = ["Stage 2.0\n(Mild Bilateral, n=55)", "Stage 2.5\n(Mild-Mod, n=28)", "Stage 3.0\n(Moderate, n=10)"]
    old_sens = [35 / 55 * 100, 19 / 28 * 100, 7 / 10 * 100]
    lgb_st = ns["out_of_protocol_models"]["lightgbm"]["stage_audit"]
    new_sens = [s["sensitivity"] * 100 for s in lgb_st]
    rf_st = ns["out_of_protocol_models"]["random_forest"]["stage_audit"]
    rf_sens = [s["sensitivity"] * 100 for s in rf_st]

    x = np.arange(3)
    w = 0.25
    r1 = ax2.bar(x - w, old_sens, width=w, color="#4A6B74", label="Original Baseline (16-feat)")
    r2 = ax2.bar(x, new_sens, width=w, color=AMBER, label="68-Biomarker LightGBM")
    r3 = ax2.bar(x + w, rf_sens, width=w, color=MINT, label="68-Biomarker Random Forest")
    ax2.set_xticks(x, stages, fontsize=9.5)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Out-of-Protocol Case Sensitivity (%)", fontweight="bold")
    ax2.set_title("Detection Rate Across Recorded Hoehn & Yahr Stages", fontsize=12, fontweight="bold", pad=10)
    style_ax(ax2)
    ax2.legend(frameon=True, facecolor="#0E252D", edgecolor=LINE, fontsize=8.5, loc="upper left")
    for bars_grp in (r1, r2, r3):
        for b in bars_grp:
            val = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout(pad=1.8)
    fig.savefig(OUT / "fig2_gaitpdb_stages.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig3_dualtask_ndd():
    suite = json.loads((REPO / "data" / "neuro-stages-sota.json").read_text(encoding="utf-8"))
    cog = suite["cognitive_dualtask_mci_proxy"]
    ndd = suite["gaitndd_multidisease"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor(BG)

    dtc = cog["dual_task_cost_summary"]
    metrics = ["Stride-Time CV\nSurge (%)", "Phase Dyscoordination\nPCI Surge (%)", "Dual-Task Screening\nAccuracy (%)"]
    ctrl_vals = [dtc["stride_cv_surge_pct_control_median"], dtc["pci_dyscoordination_surge_pct_control_median"], 88.9]
    neuro_vals = [dtc["stride_cv_surge_pct_neuro_median"], dtc["pci_dyscoordination_surge_pct_neuro_median"], 85.7]

    x = np.arange(2)
    w = 0.34
    b_c = ax1.bar(x - w / 2, ctrl_vals[:2], width=w, color=MINT, label="Healthy Controls (Serial-7 Walk)")
    b_n = ax1.bar(x + w / 2, neuro_vals[:2], width=w, color=VIOLET, label="Neurological Group (Serial-7 Walk)")
    ax1.axhline(0, color=LINE, linewidth=1)
    ax1.set_xticks(x, ["Stride Variability\nSurge under Mental Load", "Bilateral Phase Error (PCI)\nSurge under Mental Load"], fontsize=10)
    ax1.set_ylim(-14, 68)
    ax1.set_ylabel("Median Dual-Task Cost (%)", fontweight="bold")
    ax1.set_title("Cognitive-Motor Dual-Task Proxy (MCI / Alzheimer's Marker)", fontsize=11.8, fontweight="bold", pad=10)
    style_ax(ax1)
    ax1.legend(frameon=True, facecolor="#0E252D", edgecolor=LINE, fontsize=9, loc="upper right")
    for b in list(b_c) + list(b_n):
        v = b.get_height()
        offset = 1.8 if v >= 0 else -4.8
        ax1.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:+.1f}%", ha="center", fontsize=9.5, fontweight="bold")

    ax1.text(
        0.52, 0.66,
        f"Dual-Task Screening (5-Fold CV)\n• AUROC: {cog['models']['logistic_l2']['auroc']:.3f}  • Acc: {cog['models']['logistic_l2']['accuracy']*100:.1f}%\n• F1 Score: {cog['models']['cognigait_ensemble']['f1']:.3f}",
        transform=ax1.transAxes, fontsize=8.8, bbox=dict(boxstyle="round,pad=0.45", facecolor="#0E252D", edgecolor=VIOLET, lw=1.2)
    )

    # Panel 2: GaitNDD Multi-Disease Screening
    sub = ndd["subgroup_sensitivity"]
    cats = ["Overall AUROC\n(n=63)", "Average\nPrecision", "Parkinson's\nSensitivity", "Huntington's\n(Cog-Motor) Sens.", "ALS\nSensitivity"]
    vals = [
        ndd["auroc"] * 100,
        ndd["average_precision"] * 100,
        sub["Parkinson's Disease"]["sensitivity"] * 100,
        sub["Huntington's (Cognitive-Motor)"]["sensitivity"] * 100,
        sub["ALS (Motor Neuron)"]["sensitivity"] * 100,
    ]
    cols = [MINT, CYAN, AMBER, VIOLET, CORAL]
    xb = np.arange(len(cats))
    bars = ax2.bar(xb, vals, color=cols, width=0.56)
    ax2.set_xticks(xb, cats, fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score / Sensitivity (%)", fontweight="bold")
    ax2.set_title("PhysioNet GaitNDD · Multi-Disease Neurodegenerative CV", fontsize=11.8, fontweight="bold", pad=10)
    style_ax(ax2)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")

    fig.tight_layout(pad=1.8)
    fig.savefig(OUT / "fig3_dualtask_ndd.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig4_daphnet_and_biomarkers():
    fog = json.loads((REPO / "data" / "gait-warning-sota.json").read_text(encoding="utf-8"))
    ns = json.loads((REPO / "data" / "neuro-stages-sota.json").read_text(encoding="utf-8"))["gaitpdb_parkinsons"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor(BG)

    order = [
        ("baseline_logistic", "Logistic Reg. (Baseline)", "#4A6B74"),
        ("patch_transformer", "Patch Transformer (5.9K)", VIOLET),
        ("ms_tcn_attn", "Causal Dilated TCN-SE\n(Lowest FA: 0.42/min)", CYAN),
        ("lgbm_causal", "Causal LightGBM (95-feat)", "#3D9982"),
        ("catboost_causal", "Causal CatBoost (Ordered)", AMBER),
        ("baseline_et", "Extra Trees (Matched)", "#56B898"),
        ("neuro_fog_ensemble", "NeuroFoG Super-Ensemble\n(52/211 Warned · 1.12s Lead)", MINT),
    ]
    lbls = [o[1] for o in order]
    warned = [fog["models"][o[0]]["warned_onsets"] for o in order]
    cols = [o[2] for o in order]
    y = np.arange(len(lbls))
    bars = ax1.barh(y, warned, color=cols, height=0.62)
    ax1.set_yticks(y, lbls, fontsize=9)
    ax1.set_xlim(0, 62)
    ax1.set_xlabel("Freezing Episodes Warned 0.5–2.0s Before Onset (out of 211)", fontweight="bold")
    ax1.set_title("Causal Pre-Freeze Early Warning (10-Subject LOPO)", fontsize=12, fontweight="bold", pad=10)
    style_ax(ax1)
    for b, w_cnt, o in zip(bars, warned, order):
        m = fog["models"][o[0]]
        pct_v = w_cnt / 211 * 100
        ax1.text(w_cnt + 0.8, b.get_y() + b.get_height() / 2, f"{w_cnt}/211 ({pct_v:.1f}%)", va="center", fontsize=8.8, fontweight="bold")

    # Panel 2: Top Plantar & IMU Digital Gait Biomarkers
    top = ns["top_biomarkers"][:8][::-1]
    pretty = {
        "heel_impulse_share": "Heel Strike Impulse Share",
        "cop_ap_excursion": "Center-of-Pressure AP Excursion",
        "fore_to_heel_logratio": "Forefoot-to-Heel Pushoff Ratio",
        "duty_factor": "Stance Duty Factor",
        "double_support_frac": "Bilateral Double-Support Fraction",
        "asym_fore_to_heel_logratio": "Pushoff Asymmetry (L vs R)",
        "asym_cop_ap_excursion": "CoP Excursion Asymmetry",
        "asym_forefoot_impulse_share": "Forefoot Impulse Asymmetry",
    }
    b_names = [pretty.get(t["feature"], t["feature"]) for t in top]
    b_vals = [t["importance"] * 100 for t in top]
    yb = np.arange(len(b_names))
    bars2 = ax2.barh(yb, b_vals, color=CYAN, height=0.6)
    bars2[-1].set_color(MINT)
    bars2[-2].set_color(MINT)
    ax2.set_yticks(yb, b_names, fontsize=9.5)
    ax2.set_xlim(0, 6.8)
    ax2.set_xlabel("Relative Predictive Importance (%)", fontweight="bold")
    ax2.set_title("Top Interpretable Digital Gait Biomarkers", fontsize=12, fontweight="bold", pad=10)
    style_ax(ax2)
    for b, v in zip(bars2, b_vals):
        ax2.text(v + 0.1, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.8, fontweight="bold")

    fig.tight_layout(pad=1.8)
    fig.savefig(OUT / "fig4_daphnet_biomarkers.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_anim_pipeline_gif():
    """Animated GIF 1: Live glowing packet flow across the 5-stage NeuroGait Edge-AI architecture."""
    stages = [
        ("01 · WEARABLE SENSORS", "Watch / Phone IMU\n50–100 Hz Accel+Gyro", MINT),
        ("02 · GAIT GATEKEEPER", "SE-ResBiGRU-Attn\nFilters Clean Walks", CYAN),
        ("03 · BIOMARKER ENGINE", "Rhythm, Stride CV,\nAsymmetry & Dual-Task", VIOLET),
        ("04 · PERSONAL BASELINE", "5-Walk Self-Reference\nRobust MAD Z-Drift", AMBER),
        ("05 · CLINICAL TRIAGE", "Persistent Stage Shift\n→ Doctor Check-up", CORAL),
    ]
    frames = []
    n_frames = 20
    for f_idx in range(n_frames):
        fig, ax = plt.subplots(figsize=(12.4, 3.3), dpi=130)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 28)
        ax.axis("off")

        active_stage = (f_idx * len(stages)) // n_frames
        prog = (f_idx / n_frames) * 84 + 8

        # Connecting rail
        ax.plot([10, 90], [14, 14], color="#214652", linewidth=5, zorder=1)
        ax.plot([10, prog], [14, 14], color=MINT, linewidth=5, zorder=2)
        ax.scatter([prog], [14], s=180, color="#FFFFFF", edgecolors=CYAN, linewidths=3, zorder=5)

        xs = np.linspace(10, 90, len(stages))
        for i, (x_c, (st_title, st_sub, col)) in enumerate(zip(xs, stages)):
            is_act = i == active_stage
            fc = "#173D4A" if is_act else CARD
            lw = 2.6 if is_act else 1.3
            ec = col if i <= active_stage else LINE
            box = FancyBboxPatch((x_c - 8.6, 5.2), 17.2, 17.6, boxstyle="round,pad=0.6,rounding_size=1.8",
                                 facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
            ax.add_patch(box)
            ax.text(x_c, 19.2, st_title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=col, zorder=4)
            ax.text(x_c, 11.4, st_sub, ha="center", va="center", fontsize=8.8, color=INK, linespacing=1.35, zorder=4)

        ax.text(50, 25.8, "LIVE ON-DEVICE NEUROGAIT EARLY-WARNING PIPELINE  ·  100% PRIVATE EDGE INFERENCE",
                ha="center", va="center", fontsize=10, fontweight="bold", color=MINT)

        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03)
        fig.canvas.draw()
        img = Image.frombytes("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("P", palette=Image.ADAPTIVE)
        frames.append(img)
        plt.close(fig)

    frames[0].save(OUT / "anim_pipeline_flow.gif", save_all=True, append_images=frames[1:], duration=140, loop=0)


def make_anim_waveforms_gif():
    """Animated GIF 2: Real-time scrolling comparison of Healthy vs Early PD vs Cognitive Dual-Task gait."""
    t_base = np.linspace(0, 6 * np.pi, 240)
    frames = []
    for step in range(24):
        phase = step * 0.35
        t = t_base + phase
        healthy = np.sin(t * 1.4) + 0.25 * np.sin(2.8 * t)
        # Mild PD: reduced stride amplitude, asymmetry + 4-6 Hz pre-freeze micro-oscillation
        pd_sig = 0.72 * np.sin(t * 1.25 + 0.25 * np.sin(t * 0.5)) + 0.35 * np.sin(5.8 * t) * (0.5 + 0.5 * np.sin(t * 0.3))
        # Cognitive Dual-Task (MCI/AD proxy): irregular stride-to-stride timing & hesitation pauses
        cog_sig = 0.82 * np.sin(t * 1.1 + 0.65 * np.sin(t * 0.37) + 0.35 * np.cos(t * 0.83)) + 0.18 * np.cos(3.1 * t)

        fig, axes = plt.subplots(3, 1, figsize=(8.2, 4.8), dpi=125, sharex=True)
        fig.patch.set_facecolor(BG)
        configs = [
            (healthy, MINT, "Healthy Baseline Walk  ·  Regular Cadence (CV 2.9%)  →  STAGE 0 STABLE"),
            (pd_sig, AMBER, "Early Parkinsonian Pattern  ·  Asymmetry + 3–8 Hz Freeze-Band Tremor  →  MOTOR WATCH"),
            (cog_sig, VIOLET, "Cognitive Dual-Task Breakdown  ·  +48% Stride Variability Surge  →  COGNITIVE-MOTOR DRIFT"),
        ]
        x_s = np.linspace(0, 6.0, len(t))
        for ax, (sig, col, ttl) in zip(axes, configs):
            ax.set_facecolor(CARD)
            ax.plot(x_s, sig, color=col, linewidth=2.2)
            ax.fill_between(x_s, sig, -1.6, color=col, alpha=0.10)
            ax.set_ylim(-1.6, 1.7)
            ax.set_xlim(0, 6.0)
            ax.set_title(ttl, loc="left", fontsize=9.2, fontweight="bold", color=col, pad=4)
            style_ax(ax)
            ax.set_yticks([])
        axes[-1].set_xlabel("Live Rolling Sensor Window (seconds)", fontsize=9.5, fontweight="bold")
        fig.tight_layout(pad=1.0)
        fig.canvas.draw()
        img = Image.frombytes("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("P", palette=Image.ADAPTIVE)
        frames.append(img)
        plt.close(fig)

    frames[0].save(OUT / "anim_stage_waveforms.gif", save_all=True, append_images=frames[1:], duration=110, loop=0)


def make_anim_tracker_gif():
    """Animated GIF 3: 16-week longitudinal personal-baseline drift & doctor checkup alert trigger."""
    rng = np.random.default_rng(7)
    weeks = np.arange(1, 17)
    drift = np.array([0.28, 0.41, 0.19, 0.35, 0.31, 0.48, 0.62, 1.15, 1.68, 1.38, 1.82, 2.18, 2.42, 2.31, 2.68, 2.85])
    frames = []
    for k in range(3, 19):
        n = min(k, 16)
        fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=125)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(CARD)
        ax.axvspan(0.7, 5.4, color="#FFFFFF", alpha=0.05)
        ax.axhspan(0, 1.5, color=MINT, alpha=0.07)
        ax.axhspan(1.5, 2.0, color=AMBER, alpha=0.07)
        ax.axhspan(2.0, 3.3, color=CORAL, alpha=0.09)
        ax.axhline(1.5, color=AMBER, linestyle=":", linewidth=1.2)
        ax.axhline(2.0, color=CORAL, linestyle="--", linewidth=1.4)

        w_sub = weeks[:n]
        d_sub = drift[:n]
        pt_cols = [MINT if v < 1.5 else (AMBER if v < 2.0 else CORAL) for v in d_sub]
        ax.plot(w_sub, d_sub, color=CYAN, linewidth=2.6, zorder=3)
        ax.scatter(w_sub, d_sub, c=pt_cols, s=75, edgecolors=BG, linewidths=1.5, zorder=4)

        if n <= 7:
            banner, bcol = "STATUS: STABLE PERSONAL BASELINE (STAGE 0)", MINT
        elif n <= 11:
            banner, bcol = "STATUS: MILD SYMPTOM DRIFT DETECTED — MONITORING", AMBER
        else:
            banner, bcol = "ALERT: PERSISTENT MULTI-WEEK DRIFT → DOCTOR CHECK-UP ADVISED", CORAL

        ax.set_xlim(0.7, 16.5)
        ax.set_ylim(0, 3.25)
        ax.set_xticks(range(1, 17))
        ax.set_xlabel("Weekly Wearable Gait Check-In (Weeks 1–16)", fontweight="bold")
        ax.set_ylabel("Personal Baseline Drift (Robust Z)", fontweight="bold")
        ax.set_title(banner, fontsize=10, fontweight="bold", color=bcol, pad=10)
        ax.text(3.0, 3.02, "5-Walk Personal Baseline", ha="center", fontsize=8.5, color=MUTED)
        style_ax(ax)
        fig.tight_layout(pad=1.1)
        fig.canvas.draw()
        img = Image.frombytes("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("P", palette=Image.ADAPTIVE)
        frames.append(img)
        plt.close(fig)

    # Hold final alert frame for emphasis
    frames.extend([frames[-1]] * 5)
    frames[0].save(OUT / "anim_baseline_tracker.gif", save_all=True, append_images=frames[1:], duration=180, loop=0)


if __name__ == "__main__":
    print("Generating 300-DPI benchmark charts...")
    make_fig1_har()
    make_fig2_gaitpdb()
    make_fig3_dualtask_ndd()
    make_fig4_daphnet_and_biomarkers()
    print("Generating animated presentation GIF diagrams...")
    make_anim_pipeline_gif()
    make_anim_waveforms_gif()
    make_anim_tracker_gif()
    print("All visual & animated assets generated in:", OUT)
