"""Generate clean, non-AI-ish, editorial light-theme 300-DPI scientific charts
and 6 smooth looping Animated GIF diagrams for the 22-slide IIEST Final Presentation.

Palette matches IIEST Shibpur academic slides + Apple Health / Nature Medicine editorial style:
  Surface: #F8FAFC / #FFFFFF | Card: #F1F5F9 | Border: #CBD5E1
  Navy Ink: #0F172A / #1E3A8A | Medical Emerald: #0D9488 | Cobalt: #2563EB
  Violet: #6D28D9 | Amber: #D97706 | Crimson: #DC2626
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "ppt_v2"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#FFFFFF"
PANEL = "#F8FAFC"
LINE = "#CBD5E1"
GRID = "#E2E8F0"
INK = "#0F172A"
NAVY = "#1E3A5F"
MUTED = "#475569"
TEAL = "#0D9488"
BLUE = "#2563EB"
VIOLET = "#6D28D9"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": LINE,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.alpha": 0.9,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11,
})


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)
    ax.grid(True, linestyle="--", linewidth=0.8)


def fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    return Image.frombytes("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("P", palette=Image.ADAPTIVE)


# -------------------- 4 STATIC 300-DPI CHARTS --------------------

def make_chart1_har():
    exp = json.loads((REPO / "data" / "experiment.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    order = [
        ("cnn", "1D CNN"),
        ("lstm", "LSTM"),
        ("cnn_lstm_aug", "CNN-LSTM + Aug"),
        ("cnn_lstm", "CNN-LSTM"),
        ("se_resbigru", "SE-ResBiGRU-Attn (New ONNX)"),
        ("random_forest", "Random Forest"),
        ("logistic", "Logistic Regression"),
        ("svm", "RBF SVM"),
        ("stacked_gbm", "Stacked LGBM-SVM (SOTA)"),
    ]
    names = [lbl for _, lbl in order]
    accs = [exp["models"][k]["accuracy"] * 100 for k, _ in order]
    cols = [SLATE] * len(order)
    cols[4] = BLUE
    cols[-1] = TEAL

    y = np.arange(len(names))
    bars = ax1.barh(y, accs, color=cols, height=0.62)
    ax1.set_yticks(y, names, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(80, 99.5)
    ax1.set_xlabel("Held-Out Participant Accuracy (%)", fontweight="bold")
    ax1.set_title("9-Model Clean Test Accuracy (UCI HAR)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax1)
    for b, v in zip(bars, accs):
        ax1.text(v + 0.28, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.8, fontweight="bold", color=INK)

    conds = ["clean", "noise_0.1", "noise_0.3", "noise_0.5", "rotation_15", "rotation_30", "missing_10"]
    xlbls = ["Clean", "Noise\n0.1σ", "Noise\n0.3σ", "Noise\n0.5σ", "Rot.\n±15°", "Rot.\n±30°", "Drop\n10%"]
    rob = exp["robustness"]
    series = [
        ("cnn", "1D CNN", "#94A3B8", "--"),
        ("cnn_lstm", "CNN-LSTM", VIOLET, "--"),
        ("cnn_lstm_aug", "CNN-LSTM + Aug", AMBER, "-."),
        ("se_resbigru", "SE-ResBiGRU-Attn (Physics)", TEAL, "-"),
    ]
    x = np.arange(len(conds))
    for mk, mlbl, col, ls in series:
        vals = [next(r["f1_macro"] * 100 for r in rob if r["model"] == mk and r["condition"] == c) for c in conds]
        ax2.plot(x, vals, marker="o", markersize=6.5 if mk == "se_resbigru" else 4.8,
                 linewidth=3.0 if mk == "se_resbigru" else 1.8, linestyle=ls, color=col, label=mlbl)
    ax2.set_xticks(x, xlbls, fontsize=9)
    ax2.set_ylim(38, 96)
    ax2.set_ylabel("Macro F1 Score (%)", fontweight="bold")
    ax2.set_title("Perturbation & 3D Orientation Resilience", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax2)
    ax2.legend(frameon=True, facecolor=BG, edgecolor=LINE, fontsize=8.8, loc="lower left")

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "light_fig1_har.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_chart2_fog():
    fog = json.loads((REPO / "data" / "gait-warning-sota.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)

    order = [
        ("baseline_logistic", "Logistic Reg. (Baseline)", "#94A3B8"),
        ("patch_transformer", "Patch Transformer (5.9K)", VIOLET),
        ("ms_tcn_attn", "Causal Dilated TCN-SE", BLUE),
        ("lgbm_causal", "Causal LightGBM (95-feat)", "#0EA5E9"),
        ("catboost_causal", "Causal CatBoost", AMBER),
        ("baseline_et", "Extra Trees (Matched)", "#10B981"),
        ("neuro_fog_ensemble", "NeuroFoG Super-Ensemble", TEAL),
    ]
    y = np.arange(len(order))
    warned = [fog["models"][k]["warned_onsets"] for k, _, _ in order]
    bars = ax1.barh(y, warned, color=[c for _, _, c in order], height=0.60)
    ax1.set_yticks(y, [lbl for _, lbl, _ in order], fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 64)
    ax1.set_xlabel("Freeze Episodes Warned 0.5–2.0s Ahead (of 211)", fontweight="bold")
    ax1.set_title("Daphnet Pre-Freeze Warning (10-Subject LOPO)", fontsize=11.8, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax1)
    for b, w in zip(bars, warned):
        ax1.text(w + 0.9, b.get_y() + b.get_height() / 2, f"{w}/211 ({w/211*100:.1f}%)", va="center", fontsize=8.8, fontweight="bold")

    # Right panel: Operating point scatter (False Alerts/min vs Recall %)
    pts = [
        ("Logistic", 0.28, 8 / 211 * 100, "#64748B"),
        ("Patch Transformer", 0.81, 20 / 211 * 100, VIOLET),
        ("Causal TCN-SE\n(Best Neural Precision)", 0.42, 24 / 211 * 100, BLUE),
        ("Extra Trees", 0.71, 46 / 211 * 100, "#10B981"),
        ("CatBoost", 1.39, 42 / 211 * 100, AMBER),
        ("NeuroFoG Ensemble\n(Highest Recall: 24.6%)", 1.26, 52 / 211 * 100, TEAL),
    ]
    ax2.axvline(1.0, color=RED, linestyle="--", linewidth=1.2, label="Inner Validation Target (1.0 FA/min)")
    for name, fa, rec, col in pts:
        ax2.scatter([fa], [rec], s=150, color=col, edgecolors=INK, linewidths=1.0, zorder=4)
        dx, dy = (0.04, 0.8) if "CatBoost" not in name else (0.04, -2.3)
        if "Ensemble" in name:
            dx, dy = (-0.42, 1.4)
        ax2.text(fa + dx, rec + dy, name, fontsize=8.6, fontweight="bold", color=INK)
    ax2.set_xlim(0.1, 1.75)
    ax2.set_ylim(0, 29.5)
    ax2.set_xlabel("False Alerts per Eligible Walking Minute", fontweight="bold")
    ax2.set_ylabel("Pre-Freeze Event Recall (%)", fontweight="bold")
    ax2.set_title("Recall vs. False-Alert Trade-off Across Models", fontsize=11.8, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax2)
    ax2.legend(frameon=True, facecolor=BG, edgecolor=LINE, fontsize=8.8, loc="lower right")

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "light_fig2_fog.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_chart3_gaitpdb():
    ns = json.loads((REPO / "data" / "neuro-stages-sota.json").read_text(encoding="utf-8"))["gaitpdb_parkinsons"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)

    models = [
        ("Original Repo (16-feat)", 0.745, 0.745),
        ("Logistic Reg. (68-feat)", ns["out_of_protocol_models"]["logistic_l2"]["macro_study_auroc"], ns["subject_cv5_models"]["logistic_l2"]["auroc"]),
        ("CatBoost Ordered", ns["out_of_protocol_models"]["catboost"]["macro_study_auroc"], ns["subject_cv5_models"]["catboost"]["auroc"]),
        ("Extra Trees (250)", ns["out_of_protocol_models"]["extra_trees"]["macro_study_auroc"], ns["subject_cv5_models"]["extra_trees"]["auroc"]),
        ("Random Forest (300)", ns["out_of_protocol_models"]["random_forest"]["macro_study_auroc"], ns["subject_cv5_models"]["random_forest"]["auroc"]),
        ("NeuroGait Ensemble", ns["out_of_protocol_models"]["neuro_gait_ensemble"]["macro_study_auroc"], ns["subject_cv5_models"]["neuro_gait_ensemble"]["auroc"]),
    ]
    y = np.arange(len(models))
    h = 0.36
    ax1.barh(y - h / 2, [m[1] for m in models], height=h, color=BLUE, label="Out-of-Hospital Protocol Holdout")
    b2 = ax1.barh(y + h / 2, [m[2] for m in models], height=h, color=TEAL, label="5-Fold Subject-Held-Out CV")
    ax1.axvline(0.745, color=RED, linestyle="--", linewidth=1.3, label="Prior Baseline (0.745)")
    ax1.set_yticks(y, [m[0] for m in models], fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0.65, 0.96)
    ax1.set_xlabel("AUROC", fontweight="bold")
    ax1.set_title("Parkinson's vs. Control (n = 165, PhysioNet GaitPDB)", fontsize=11.8, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax1)
    ax1.legend(frameon=True, facecolor=BG, edgecolor=LINE, fontsize=8.3, loc="lower right")
    for b in b2:
        v = b.get_width()
        ax1.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.6, fontweight="bold", color=NAVY)

    stages = ["H&Y Stage 2.0\n(Mild, n=55)", "H&Y Stage 2.5\n(Mild-Mod, n=28)", "H&Y Stage 3.0\n(Moderate, n=10)"]
    old_s = [35 / 55 * 100, 19 / 28 * 100, 7 / 10 * 100]
    lgb_s = [s["sensitivity"] * 100 for s in ns["out_of_protocol_models"]["lightgbm"]["stage_audit"]]
    rf_s = [s["sensitivity"] * 100 for s in ns["out_of_protocol_models"]["random_forest"]["stage_audit"]]

    x = np.arange(3)
    w = 0.25
    r1 = ax2.bar(x - w, old_s, width=w, color="#94A3B8", label="Prior Baseline (16-feat)")
    r2 = ax2.bar(x, lgb_s, width=w, color=AMBER, label="68-Biomarker LightGBM")
    r3 = ax2.bar(x + w, rf_s, width=w, color=TEAL, label="68-Biomarker Random Forest")
    ax2.set_xticks(x, stages, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Out-of-Hospital Case Sensitivity (%)", fontweight="bold")
    ax2.set_title("Case Sensitivity by Recorded Hoehn & Yahr Stage", fontsize=11.8, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax2)
    ax2.legend(frameon=True, facecolor=BG, edgecolor=LINE, fontsize=8.5, loc="upper left")
    for grp in (r1, r2, r3):
        for b in grp:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "light_fig3_gaitpdb.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_chart4_dualtask_ndd():
    suite = json.loads((REPO / "data" / "neuro-stages-sota.json").read_text(encoding="utf-8"))
    cog = suite["cognitive_dualtask_mci_proxy"]
    ndd = suite["gaitndd_multidisease"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    dtc = cog["dual_task_cost_summary"]

    x = np.arange(2)
    w = 0.33
    c_vals = [dtc["stride_cv_surge_pct_control_median"], dtc["pci_dyscoordination_surge_pct_control_median"]]
    n_vals = [dtc["stride_cv_surge_pct_neuro_median"], dtc["pci_dyscoordination_surge_pct_neuro_median"]]
    b1 = ax1.bar(x - w / 2, c_vals, width=w, color=TEAL, label="Healthy Controls (Serial-7 Walk)")
    b2 = ax1.bar(x + w / 2, n_vals, width=w, color=VIOLET, label="Neurological Group (Serial-7 Walk)")
    ax1.axhline(0, color=SLATE, linewidth=1)
    ax1.set_xticks(x, ["Stride-Time Variability\nSurge Under Load", "Bilateral Phase Error (PCI)\nSurge Under Load"], fontsize=9.8, fontweight="bold")
    ax1.set_ylim(-14, 66)
    ax1.set_ylabel("Median Dual-Task Cost (%)", fontweight="bold")
    ax1.set_title("Cognitive Dual-Task Interference (MCI / AD Proxy)", fontsize=11.8, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax1)
    ax1.legend(frameon=True, facecolor=BG, edgecolor=LINE, fontsize=8.6, loc="upper right")
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + (2.0 if v >= 0 else -5.0), f"{v:+.1f}%", ha="center", fontsize=9.2, fontweight="bold")

    ax1.text(
        0.50, 0.63,
        "5-Fold Dual-Task Screening\n• AUROC: 0.857   • Acc: 88.9%\n• F1 Score: 0.913",
        transform=ax1.transAxes, fontsize=8.8, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F5F3FF", edgecolor=VIOLET, lw=1.2)
    )

    sub = ndd["subgroup_sensitivity"]
    cats = ["Overall\nAUROC", "Average\nPrecision", "Parkinson's\nRecall", "Huntington's\nRecall", "ALS\nRecall"]
    vals = [
        ndd["auroc"] * 100,
        ndd["average_precision"] * 100,
        sub["Parkinson's Disease"]["sensitivity"] * 100,
        sub["Huntington's (Cognitive-Motor)"]["sensitivity"] * 100,
        sub["ALS (Motor Neuron)"]["sensitivity"] * 100,
    ]
    cols = [NAVY, BLUE, TEAL, VIOLET, AMBER]
    xb = np.arange(len(cats))
    bars = ax2.bar(xb, vals, color=cols, width=0.54)
    ax2.set_xticks(xb, cats, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Performance (%)", fontweight="bold")
    ax2.set_title("PhysioNet GaitNDD Multi-Disease CV (n = 63)", fontsize=11.8, fontweight="bold", color=NAVY, pad=10)
    clean_ax(ax2)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9.2, fontweight="bold")

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "light_fig4_dualtask_ndd.png", dpi=300, facecolor=BG)
    plt.close(fig)


# -------------------- 6 CRISP LIGHT-THEME ANIMATED GIF DIAGRAMS --------------------

def make_anim1_brain_gait():
    """Animated GIF 1: Dual Brain-to-Gait Clinical Pathways (Clean Scientific Schematic, zero AI-glow slop!)."""
    frames = []
    for f in range(20):
        fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=125)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 76)
        ax.axis("off")

        # Top Brain Control Node Boxes
        b1 = FancyBboxPatch((6, 52), 40, 18, boxstyle="round,pad=0.6,rounding_size=2.5", facecolor="#ECFDF5", edgecolor=TEAL, linewidth=2.0)
        b2 = FancyBboxPatch((54, 52), 40, 18, boxstyle="round,pad=0.6,rounding_size=2.5", facecolor="#F5F3FF", edgecolor=VIOLET, linewidth=2.0)
        ax.add_patch(b1); ax.add_patch(b2)
        ax.text(26, 64.2, "BASAL GANGLIA LOOP", ha="center", fontsize=9.5, fontweight="bold", color=TEAL)
        ax.text(26, 57.5, "Substantia Nigra → Motor Pacemaker\nControls Automatic Stride & Symmetry", ha="center", fontsize=8.0, color=INK)
        ax.text(74, 64.2, "CORTICAL–HIPPOCAMPAL LOOP", ha="center", fontsize=9.5, fontweight="bold", color=VIOLET)
        ax.text(74, 57.5, "Prefrontal Executive + Memory Circuit\nGoverns Dual-Task Walking Attention", ha="center", fontsize=8.0, color=INK)

        # Animated descending neural impulse dots
        frac = (f % 10) / 10.0
        ax.plot([26, 26], [51.5, 31], color=TEAL, linewidth=2.5, linestyle="--")
        ax.plot([74, 74], [51.5, 31], color=VIOLET, linewidth=2.5, linestyle="--")
        ax.scatter([26], [51.5 - frac * 20.5], s=130, color=TEAL, edgecolors=BG, linewidths=2, zorder=5)
        ax.scatter([74], [51.5 - frac * 20.5], s=130, color=VIOLET, edgecolors=BG, linewidths=2, zorder=5)

        # Lower Biomarker Readout Boxes with live animated mini-waves
        m1 = FancyBboxPatch((6, 6), 40, 24, boxstyle="round,pad=0.6,rounding_size=2.5", facecolor=PANEL, edgecolor=TEAL, linewidth=1.8)
        m2 = FancyBboxPatch((54, 6), 40, 24, boxstyle="round,pad=0.6,rounding_size=2.5", facecolor=PANEL, edgecolor=VIOLET, linewidth=1.8)
        ax.add_patch(m1); ax.add_patch(m2)
        ax.text(26, 25.5, "Parkinson's Motor Biomarkers", ha="center", fontsize=9.0, fontweight="bold", color=NAVY)
        ax.text(74, 25.5, "Alzheimer's / MCI Proxy Markers", ha="center", fontsize=9.0, fontweight="bold", color=NAVY)

        xs = np.linspace(9, 43, 90)
        ph = f * 0.38
        yw1 = 15.5 + 3.8 * np.sin((xs - 9) * 0.45 + ph) + 1.5 * np.sin((xs - 9) * 1.9 + ph * 2)
        ax.plot(xs, yw1, color=TEAL, linewidth=2.0)
        ax.text(26, 8.5, "Asymmetry · Reduced CoP · 3–8 Hz Freeze", ha="center", fontsize=7.6, fontweight="bold", color=MUTED)

        xs2 = np.linspace(57, 91, 90)
        yw2 = 15.5 + 4.0 * np.sin((xs2 - 57) * 0.36 + 0.7 * np.sin((xs2 - 57) * 0.18 + ph) + ph)
        ax.plot(xs2, yw2, color=VIOLET, linewidth=2.0)
        ax.text(74, 8.5, "+47.7% Stride CV Surge Under Mental Load", ha="center", fontsize=7.6, fontweight="bold", color=MUTED)

        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames[0].save(OUT / "anim_light_brain_gait.gif", save_all=True, append_images=frames[1:], duration=120, loop=0)


def make_anim2_wearables():
    """Animated GIF 2: Multi-Device Sensor Sync -> On-Device Edge Hub -> Doctor Checkup Triage."""
    frames = []
    for f in range(20):
        fig, ax = plt.subplots(figsize=(6.2, 4.5), dpi=125)
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")

        sources = [
            (18, 57, "SMARTWATCH", "Wrist 6-Axis IMU\nArm Swing & Tremor", TEAL, "#ECFDF5"),
            (18, 37, "SMARTPHONE", "Pocket 50 Hz IMU\n30s Walk & Dual-Task", BLUE, "#EFF6FF"),
            (18, 17, "SMART INSOLE", "16 Plantar Sensors\nCoP & Push-Off Force", AMBER, "#FFFBEB"),
        ]
        t_prog = (f % 10) / 10.0

        # Central Hub
        hub = FancyBboxPatch((47, 25), 24, 24, boxstyle="round,pad=0.6,rounding_size=3.0", facecolor="#0F172A", edgecolor=TEAL, linewidth=2.4, zorder=4)
        ax.add_patch(hub)
        ax.text(59, 41, "NEUROGAIT", ha="center", fontsize=9.8, fontweight="bold", color="#5EEAD4", zorder=5)
        ax.text(59, 34, "ONNX WASM\n< 2 ms On-Device\nZero Cloud Upload", ha="center", fontsize=7.8, color="#F8FAFC", zorder=5)

        # Output Triage Card
        tri = FancyBboxPatch((77, 25), 19, 24, boxstyle="round,pad=0.6,rounding_size=2.5", facecolor="#FEF2F2", edgecolor=RED, linewidth=2.0, zorder=4)
        ax.add_patch(tri)
        ax.text(86.5, 41.5, "STAGE ALERT", ha="center", fontsize=8.8, fontweight="bold", color=RED, zorder=5)
        ax.text(86.5, 33.5, "Persistent Drift\n→ Book Doctor\nCheck-up + CSV", ha="center", fontsize=7.8, color=INK, zorder=5)

        ax.plot([71.5, 76.5], [37, 37], color=RED, linewidth=2.5, zorder=2)
        ax.scatter([71.5 + t_prog * 5.0], [37], s=95, color=RED, zorder=6)

        for sx, sy, ttl, sub, col, fc in sources:
            box = FancyBboxPatch((3, sy - 7.5), 30, 15, boxstyle="round,pad=0.5,rounding_size=2.2", facecolor=fc, edgecolor=col, linewidth=1.8, zorder=4)
            ax.add_patch(box)
            ax.text(18, sy + 3.0, ttl, ha="center", fontsize=8.8, fontweight="bold", color=col, zorder=5)
            ax.text(18, sy - 2.8, sub, ha="center", fontsize=7.6, color=INK, zorder=5)
            ax.plot([33.5, 46.5], [sy, 37], color=col, linewidth=2.0, linestyle=":", zorder=2)
            px = 33.5 + t_prog * 13.0
            py = sy + t_prog * (37 - sy)
            ax.scatter([px], [py], s=105, color=col, edgecolors=BG, linewidths=1.5, zorder=6)

        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames[0].save(OUT / "anim_light_wearables.gif", save_all=True, append_images=frames[1:], duration=120, loop=0)


def make_anim3_pipeline():
    """Animated GIF 3: Wide 5-Stage Edge-AI Pipeline on Clean Light Canvas."""
    stages = [
        ("01 · SENSOR STREAM", "50–100 Hz 6-Axis IMU\nResample & Gravity Norm", TEAL, "#ECFDF5"),
        ("02 · WALK GATEKEEPER", "SE-ResBiGRU-Attn ONNX\n91.4% Clean · 87.7% Rot", BLUE, "#EFF6FF"),
        ("03 · BIOMARKER ENGINE", "Cadence · Stride CV · PCI\nAsymmetry · Freeze Ratio", VIOLET, "#F5F3FF"),
        ("04 · SELF BASELINE", "First 5 Walks Median/MAD\nOne-Sided Z-Drift Score", AMBER, "#FFFBEB"),
        ("05 · CHECK-UP TRIAGE", "≥3 of 5 Walks Drifted\n→ Doctor Visit + CSV", RED, "#FEF2F2"),
    ]
    frames = []
    n_frames = 20
    for f in range(n_frames):
        fig, ax = plt.subplots(figsize=(12.0, 2.75), dpi=130)
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")

        act = (f * len(stages)) // n_frames
        prog = 9 + (f / (n_frames - 1)) * 82

        ax.plot([9, 91], [12, 12], color="#E2E8F0", linewidth=6, zorder=1)
        ax.plot([9, prog], [12, 12], color=TEAL, linewidth=6, zorder=2)
        ax.scatter([prog], [12], s=190, color=BLUE, edgecolors=BG, linewidths=2.5, zorder=6)

        xs = np.linspace(10, 90, 5)
        for i, (xc, (ttl, sub, col, fc)) in enumerate(zip(xs, stages)):
            is_on = i == act
            box = FancyBboxPatch((xc - 8.6, 3.0), 17.2, 18.0, boxstyle="round,pad=0.5,rounding_size=2.0",
                                 facecolor=fc if is_on else PANEL, edgecolor=col if i <= act else LINE,
                                 linewidth=2.6 if is_on else 1.4, zorder=3)
            ax.add_patch(box)
            ax.text(xc, 17.2, ttl, ha="center", va="center", fontsize=8.3, fontweight="bold", color=col, zorder=4)
            ax.text(xc, 9.6, sub, ha="center", va="center", fontsize=8.3, color=INK, linespacing=1.35, zorder=4)

        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames[0].save(OUT / "anim_light_pipeline.gif", save_all=True, append_images=frames[1:], duration=135, loop=0)


def make_anim4_waveforms():
    """Animated GIF 4: Scrolling Clean Light-Theme 3-Regime Gait Waveforms."""
    t_base = np.linspace(0, 6 * np.pi, 220)
    frames = []
    for step in range(22):
        ph = step * 0.36
        t = t_base + ph
        w_ok = np.sin(t * 1.4) + 0.22 * np.sin(2.8 * t)
        w_pd = 0.70 * np.sin(t * 1.25 + 0.25 * np.sin(t * 0.5)) + 0.36 * np.sin(5.8 * t) * (0.5 + 0.5 * np.sin(t * 0.3))
        w_ad = 0.82 * np.sin(t * 1.1 + 0.68 * np.sin(t * 0.37) + 0.35 * np.cos(t * 0.83)) + 0.16 * np.cos(3.1 * t)

        fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.4), dpi=125, sharex=True)
        fig.patch.set_facecolor(BG)
        rows = [
            (w_ok, TEAL, "Stage 0 Healthy Stride  ·  Smooth ~1.9 Hz Harmonic (CV 2.8%)"),
            (w_pd, AMBER, "Parkinson's Pattern  ·  Asymmetry + 3–8 Hz Freeze-Band Oscillations"),
            (w_ad, VIOLET, "Dual-Task Cognitive Load  ·  +47.7% Stride-to-Stride Timing Variability"),
        ]
        xs = np.linspace(0, 6.0, len(t))
        for ax, (sig, col, ttl) in zip(axes, rows):
            ax.set_facecolor(PANEL)
            ax.plot(xs, sig, color=col, linewidth=2.2)
            ax.fill_between(xs, sig, -1.6, color=col, alpha=0.10)
            ax.set_ylim(-1.6, 1.65); ax.set_xlim(0, 6.0)
            ax.set_title(ttl, loc="left", fontsize=8.8, fontweight="bold", color=col, pad=3)
            clean_ax(ax); ax.set_yticks([])
        axes[-1].set_xlabel("Rolling 6-Second Gait Sensor Window (s)", fontsize=9, fontweight="bold")
        fig.tight_layout(pad=0.9)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames[0].save(OUT / "anim_light_waveforms.gif", save_all=True, append_images=frames[1:], duration=110, loop=0)


def make_anim5_foot_cop():
    """Animated GIF 5: 16-Sensor Plantar Foot Pressure & Center-of-Pressure (CoP) Progression."""
    # Normalized 8 sensor positions inside an insole outline
    sy = np.array([0.14, 0.27, 0.28, 0.47, 0.48, 0.70, 0.73, 0.89])
    sx_l = np.array([0.00, -0.11, 0.10, -0.13, 0.10, -0.13, 0.01, 0.11])

    frames = []
    for f in range(20):
        prog = f / 19.0  # 0 = heel strike -> 1 = toe push-off
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 4.5), dpi=125)
        fig.patch.set_facecolor(BG)

        for ax, is_pd, ttl, col in (
            (ax1, False, "Healthy Control\nFull Heel-to-Toe CoP Excursion", TEAL),
            (ax2, True, "Parkinson's Stage 2\nBlunted Push-Off & Shortened CoP", AMBER),
        ):
            ax.set_facecolor(PANEL)
            ax.set_xlim(-0.32, 0.32); ax.set_ylim(0.0, 1.04)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(LINE)
            # Foot sole silhouette
            sole = Ellipse((0, 0.52), width=0.38, height=0.88, facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=2)
            ax.add_patch(sole)

            # Active CoP y-position: healthy sweeps 0.14 -> 0.88; PD sweeps only 0.22 -> 0.64 with lateral wobble!
            cop_y_start, cop_y_end = (0.14, 0.88) if not is_pd else (0.24, 0.63)
            cur_y = cop_y_start + prog * (cop_y_end - cop_y_start)
            ys_path = np.linspace(cop_y_start, cur_y, 30)
            xs_path = 0.02 * np.sin(ys_path * 8) if not is_pd else 0.055 * np.sin(ys_path * 18)

            # 8 plantar sensors activated by proximity to cur_y
            for x_i, y_i in zip(sx_l, sy):
                act = np.exp(-((y_i - cur_y) ** 2) / 0.035)
                rad = 0.025 + 0.028 * act
                c_sens = Circle((x_i, y_i), radius=rad, facecolor=col, alpha=0.25 + 0.70 * act, edgecolor=INK, linewidth=1)
                ax.add_patch(c_sens)

            ax.plot(xs_path, ys_path, color=RED if is_pd else BLUE, linewidth=3.0, zorder=5)
            ax.scatter([xs_path[-1]], [ys_path[-1]], s=110, color=RED if is_pd else BLUE, edgecolors=BG, linewidths=2, zorder=6)
            ax.set_title(ttl, fontsize=9.2, fontweight="bold", color=NAVY, pad=6)

        fig.tight_layout(pad=1.1)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames[0].save(OUT / "anim_light_foot_cop.gif", save_all=True, append_images=frames[1:], duration=115, loop=0)


def make_anim6_tracker():
    """Animated GIF 6: Clean Light-Theme 16-Week Self-Referenced Baseline Drift & Check-up Trigger."""
    weeks = np.arange(1, 17)
    drift = np.array([0.28, 0.41, 0.19, 0.35, 0.31, 0.48, 0.62, 1.15, 1.68, 1.38, 1.82, 2.18, 2.42, 2.31, 2.68, 2.85])
    frames = []
    for k in range(3, 19):
        n = min(k, 16)
        fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=125)
        fig.patch.set_facecolor(BG); ax.set_facecolor(PANEL)

        ax.axvspan(0.7, 5.4, color="#CBD5E1", alpha=0.30)
        ax.axhspan(0, 1.5, color=TEAL, alpha=0.08)
        ax.axhspan(1.5, 2.0, color=AMBER, alpha=0.10)
        ax.axhspan(2.0, 3.25, color=RED, alpha=0.10)
        ax.axhline(1.5, color=AMBER, linestyle=":", linewidth=1.4)
        ax.axhline(2.0, color=RED, linestyle="--", linewidth=1.5)

        w_sub, d_sub = weeks[:n], drift[:n]
        p_cols = [TEAL if v < 1.5 else (AMBER if v < 2.0 else RED) for v in d_sub]
        ax.plot(w_sub, d_sub, color=BLUE, linewidth=2.6, zorder=3)
        ax.scatter(w_sub, d_sub, c=p_cols, s=75, edgecolors=BG, linewidths=1.5, zorder=4)

        if n <= 7:
            ttl, tcol = "Weeks 1–7: Stable Within Personal Baseline (Stage 0)", TEAL
        elif n <= 11:
            ttl, tcol = "Weeks 8–11: Mild Drift Detected (2/4 Walks) → Watch", AMBER
        else:
            ttl, tcol = "Weeks 12–16: Persistent Drift (3/5 Walks) → Check-up Advised!", RED

        ax.set_xlim(0.7, 16.5); ax.set_ylim(0, 3.2)
        ax.set_xticks(range(1, 17))
        ax.set_xlabel("Weekly Walk Check-In", fontweight="bold")
        ax.set_ylabel("Drift vs. Own Baseline (Robust Z)", fontweight="bold")
        ax.set_title(ttl, fontsize=9.6, fontweight="bold", color=tcol, pad=8)
        ax.text(3.05, 2.95, "5-Walk Baseline", ha="center", fontsize=8.2, fontweight="bold", color=MUTED)
        clean_ax(ax)
        fig.tight_layout(pad=1.0)
        frames.append(fig_to_pil(fig))
        plt.close(fig)

    frames.extend([frames[-1]] * 5)
    frames[0].save(OUT / "anim_light_tracker.gif", save_all=True, append_images=frames[1:], duration=175, loop=0)


def make_light_app_showcase():
    """Crisp light-mode editorial UI showcase pairing Mobile/Web PWA + Smartwatch Hardware Mockup."""
    W, H = 1560, 880
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    def fnt(sz, bold=False):
        for c in (
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        ):
            if Path(c).exists():
                return ImageFont.truetype(c, sz)
        return ImageFont.load_default()

    # Browser / PWA Card
    draw.rounded_rectangle((28, 26, 1040, 854), radius=26, fill=(255, 255, 255), outline=(203, 213, 225), width=3)
    draw.rounded_rectangle((28, 26, 1040, 82), radius=26, fill=(241, 245, 249))
    for i, c in enumerate(((239, 68, 68), (245, 158, 11), (16, 185, 129))):
        draw.ellipse((54 + i * 24, 46, 70 + i * 24, 62), fill=c)
    draw.text((146, 42), "souvikdevloper.github.io/motionlab-har/warning.html  ·  Installable PWA", fill=(30, 58, 95), font=fnt(19, True))

    # Top Panel
    draw.rounded_rectangle((56, 106, 1012, 430), radius=18, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
    draw.text((82, 124), "STEP 1 · 30s WALK ANALYSIS  (ON-DEVICE WASM ONNX)", fill=(13, 148, 136), font=fnt(17, True))
    draw.arc((95, 178, 315, 398), start=180, end=360, fill=(226, 232, 240), width=22)
    draw.arc((95, 178, 315, 398), start=180, end=310, fill=(217, 119, 6), width=22)
    draw.text((156, 246), "1.84", fill=(15, 23, 42), font=fnt(46, True))
    draw.text((118, 310), "Movement Change Index", fill=(71, 85, 105), font=fnt(17))
    draw.text((134, 340), "Moderate Drift · Stage 2", fill=(217, 119, 6), font=fnt(18, True))

    bars = [
        ("Parkinsonian Motor Rhythm Pattern", 0.74, (217, 119, 6), "74%"),
        ("Cognitive Dual-Task Load Pattern", 0.68, (109, 40, 217), "68%"),
        ("Stride Variability vs. Healthy P90", 0.81, (37, 99, 235), "1.9x"),
    ]
    for idx, (lbl, frac, col, txt) in enumerate(bars):
        y0 = 190 + idx * 72
        draw.text((365, y0 - 4), lbl, fill=(15, 23, 42), font=fnt(19, True))
        draw.rounded_rectangle((365, y0 + 26, 910, y0 + 46), radius=10, fill=(226, 232, 240))
        draw.rounded_rectangle((365, y0 + 26, 365 + int(545 * frac), y0 + 46), radius=10, fill=col)
        draw.text((926, y0 + 18), txt, fill=col, font=fnt(21, True))

    # Bottom Panel inside Browser
    draw.rounded_rectangle((56, 452, 1012, 826), radius=18, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
    draw.rounded_rectangle((80, 474, 988, 548), radius=12, fill=(254, 242, 242), outline=(220, 38, 38), width=2)
    draw.text((100, 484), "CHECK-UP ADVISED: Persistent Drift in 3 of Last 5 Weekly Walks", fill=(185, 28, 28), font=fnt(19, True))
    draw.text((100, 514), "16-week personal baseline CSV ready to share with GP / Neurologist.", fill=(127, 29, 29), font=fnt(16))

    pts_y = [770, 762, 774, 766, 768, 755, 744, 712, 682, 696, 666, 636, 622, 628, 604, 592]
    pts_x = [108 + i * 56 for i in range(16)]
    draw.line([(95, 654), (975, 654)], fill=(220, 38, 38), width=2)
    for i in range(15):
        draw.line([(pts_x[i], pts_y[i]), (pts_x[i + 1], pts_y[i + 1])], fill=(37, 99, 235), width=4)
    for x, y in zip(pts_x, pts_y):
        c = (13, 148, 136) if y > 704 else ((217, 119, 6) if y > 650 else (220, 38, 38))
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=c, outline=(255, 255, 255), width=2)

    # Smartwatch Hardware Mockup on Right
    draw.rounded_rectangle((1160, 36, 1435, 145), radius=22, fill=(51, 65, 85))
    draw.rounded_rectangle((1160, 735, 1435, 844), radius=22, fill=(51, 65, 85))
    draw.rounded_rectangle((1102, 120, 1494, 760), radius=86, fill=(30, 41, 59), outline=(100, 116, 139), width=5)
    draw.rounded_rectangle((1494, 260, 1512, 346), radius=8, fill=(100, 116, 139))
    draw.rounded_rectangle((1128, 146, 1468, 734), radius=70, fill=(11, 20, 30))

    draw.text((1168, 182), "NEUROGAIT", fill=(94, 234, 212), font=fnt(19, True))
    draw.text((1378, 182), "LIVE", fill=(56, 189, 248), font=fnt(19, True))
    draw.ellipse((1194, 238, 1402, 446), outline=(244, 63, 94), width=14)
    draw.text((1228, 310), "STAGE 2", fill=(244, 63, 94), font=fnt(32, True))
    draw.text((1224, 354), "Persistent Drift", fill=(203, 213, 225), font=fnt(19))

    draw.rounded_rectangle((1156, 476, 1440, 580), radius=20, fill=(22, 38, 54))
    draw.text((1178, 492), "Cadence: 106 spm  |  CV: 6.4%", fill=(248, 250, 252), font=fnt(17, True))
    draw.text((1178, 528), "Dual-Task Cost: +42% surge", fill=(196, 181, 253), font=fnt(17, True))

    draw.rounded_rectangle((1156, 606, 1440, 680), radius=24, fill=(244, 63, 94))
    draw.text((1204, 628), "+ Book Check-up", fill=(255, 255, 255), font=fnt(22, True))

    img.save(OUT / "light_app_showcase.png", quality=95)


if __name__ == "__main__":
    print("Generating 4 crisp light-theme 300-DPI charts...")
    make_chart1_har()
    make_chart2_fog()
    make_chart3_gaitpdb()
    make_chart4_dualtask_ndd()
    print("Generating 6 clean scientific animated GIF diagrams + UI showcase...")
    make_anim1_brain_gait()
    make_anim2_wearables()
    make_anim3_pipeline()
    make_anim4_waveforms()
    make_anim5_foot_cop()
    make_anim6_tracker()
    make_light_app_showcase()
    print("Done! All V2 presentation assets saved in:", OUT)
