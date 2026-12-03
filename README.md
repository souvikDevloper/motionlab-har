<div align="center">

<img src="docs/icon-192.svg" alt="NeuroGait Logo" width="88" height="88" />

# MotionLab · NeuroGait

### **Wearable Gait Intelligence & Multi-Stage Early-Warning Suite for Parkinson's & Cognitive-Motor Decline**

*Continuous smartphone & smartwatch movement tracking that learns your personal walking baseline, detects mild stage-by-stage motor & dual-task drift, and prompts timely clinical check-ups — 100% privately on-device.*

<p>
  <a href="https://souvikdevloper.github.io/motionlab-har/warning.html"><img src="https://img.shields.io/badge/Live_Health_Tracker-NeuroGait_PWA-127a64?style=for-the-badge&logo=pwa&logoColor=white" alt="Live NeuroGait PWA" /></a>
  <a href="https://souvikdevloper.github.io/motionlab-har/"><img src="https://img.shields.io/badge/Live_Lab-6--Class_IMU_Monitor-0e7490?style=for-the-badge&logo=plotly&logoColor=white" alt="Live IMU Monitor" /></a>
  <a href="NeuroGait_Early_Warning_Final_Presentation.pptx"><img src="https://img.shields.io/badge/Presentation-22--Slide_Animated_PPTX-d97706?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white" alt="Presentation Deck" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Edge_Inference-ONNX_WebAssembly-5b21b6?style=flat-square" alt="ONNX WebAssembly" />
  <img src="https://img.shields.io/badge/Models-PyTorch_%7C_LightGBM_%7C_CatBoost_%7C_XGBoost-1d4ed8?style=flat-square" alt="ML Stack" />
  <img src="https://img.shields.io/badge/UCI_HAR-95.55%25_Acc-059669?style=flat-square" alt="UCI HAR 95.55%" />
  <img src="https://img.shields.io/badge/Parkinson's_GaitPDB-0.890_AUROC-0284c7?style=flat-square" alt="GaitPDB 0.890 AUROC" />
  <img src="https://img.shields.io/badge/Multi--Disease_GaitNDD-95.61%25_AUROC-d97706?style=flat-square" alt="GaitNDD 95.61% AUROC" />
  <img src="https://img.shields.io/badge/Privacy-Zero_Cloud_Uploads-0f766e?style=flat-square" alt="100% On-Device" />
</p>

<img src="docs/assets/neurogait_hero.jpg" alt="NeuroGait Wearable & Brain Gait Early-Warning Banner" width="100%" />

<br />

**[🚀 Launch NeuroGait Tracker](https://souvikdevloper.github.io/motionlab-har/warning.html)** · **[📡 Launch IMU Robustness Lab](https://souvikdevloper.github.io/motionlab-har/)** · **[📊 Benchmark Results](#-clinical--sensor-benchmarks-zero-data-leakage)** · **[🧠 System Architecture](#-end-to-end-on-device-edge-ai-architecture)** · **[📑 Study Protocol](research/PROTOCOL.md)**

</div>

---

> [!IMPORTANT]
> **Research Prototype & Clinical Screening Boundary:** NeuroGait is an educational & research early-warning prototype designed to flag **persistent personal gait changes** as a reason to schedule a professional neurology or GP check-up. It does **not** diagnose Parkinson's or Alzheimer's disease. All models are evaluated on public clinical cohorts with strict participant-independent and hospital-protocol holdouts.

---

## 🌟 Why NeuroGait?

Neurodegenerative conditions such as **Parkinson's disease** and **Alzheimer's-continuum cognitive decline** progress silently across prodromal stages **5–10 years before clinical diagnosis** — by which time 60–70% of dopaminergic neurons may already be lost. Because human walking requires tight coordination between **subcortical basal ganglia motor circuits** and **hippocampal–prefrontal executive attention**, subtle shifts in gait rhythm, stride variability, left–right symmetry, and cognitive dual-tasking act as an early "sixth vital sign."

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/brain_gait_biomarkers.jpg" alt="Dual Neurological Gait Pathways" width="100%" />
      <p align="center"><sub><b>Dual Brain-to-Gait Pathways:</b> Basal ganglia motor rhythm &amp; symmetry (Parkinson's) vs. prefrontal–hippocampal dual-task attention (MCI / Alzheimer's proxy).</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/wearable_ecosystem.jpg" alt="Wearable Sensor Ecosystem" width="100%" />
      <p align="center"><sub><b>Multi-Form-Factor Ecosystem:</b> Consumer smartphones (Play Store TWA / iOS PWA), smartwatches (Apple Watch / WearOS UI), and 16-sensor smart insoles.</sub></p>
    </td>
  </tr>
</table>

### Key Highlights
- **📱 Installable Health-Tracker PWA + Smartwatch Companion UI:** Works offline via Service Worker (`sw.js`) and Web App Manifest (`manifest.webmanifest`), featuring live 30-second smartphone `DeviceMotion` IMU recording, 1-click real UCI walk replay, CSV upload, and a live wrist complication ring.
- **🔒 100% Private On-Device WebAssembly AI:** Runs 5 deep HAR neural networks (including our orientation-invariant **`SE-ResBiGRU-Attn`**) and a calibrated **`NeuroGait` Biomarker Engine** locally inside a non-blocking Web Worker via ONNX Runtime Web (`< 2 ms` inference).
- **📈 Self-Referenced Personal Baseline Tracking:** Instead of comparing an older adult against a young population norm, NeuroGait calibrates to **your first 5 walks** (median & robust MAD) and only advises a doctor check-up when worsening drift **persists across multiple weeks**.
- **🧮 Interactive Cognitive Dual-Task Test:** Compares normal walking against walking while counting backwards by 7s (*Serial-7 subtraction*), measuring the executive **Dual-Task Cost (%)** linked in clinical literature to Mild Cognitive Impairment (MCI).

---

## 🧠 End-to-End On-Device Edge-AI Architecture

<div align="center">
  <img src="docs/ppt_assets/anim_pipeline_flow.gif" alt="Animated NeuroGait Edge-AI Pipeline" width="100%" />
</div>

```mermaid
flowchart LR
    A["⌚ Phone / Watch IMU<br/>(50–100 Hz Accel + Gyro)"] --> B["🛡️ Stage 0 Gatekeeper<br/>SE-ResBiGRU-Attn ONNX"]
    B -->|"Clean Walking Bout"| C["📐 Biomarker Extractor<br/>Cadence · Stride CV · PCI<br/>Asymmetry · Freeze Band"]
    C --> D["🧠 NeuroGait ONNX Engine<br/>Motor & Dual-Task Risk<br/>+ Change Index (0–3)"]
    C --> E["📊 5-Walk Personal Baseline<br/>One-Sided Robust MAD Drift"]
    D & E --> F{"Persistence Gate<br/>(≥3 of last 5 walks?)"}
    F -->|"No (<1.5σ)"| G["🟢 Stage 0: Stable"]
    F -->|"2 of 4 (≥1.5σ)"| H["🟡 Stage 1: Monitor"]
    F -->|"3 of 5 (≥2.0σ)"| I["🔴 Stage 2: Book Doctor Check-up<br/>+ Export Clinical CSV"]
```

---

## 🖥️ Live Application & Smartwatch Companion Showcase

<div align="center">
  <img src="docs/ppt_assets/app_live_showcase.png" alt="NeuroGait PWA and Smartwatch Companion UI" width="96%" />
</div>

| Module | URL / Entry | Core Capabilities |
| :--- | :--- | :--- |
| **NeuroGait Early-Warning Health Tracker** | [`/warning.html`](https://souvikdevloper.github.io/motionlab-har/warning.html) | Live 30s phone IMU recorder, real 22s UCI walk replay, cohort stage profiles, Smartwatch complication ring, 16-week baseline drift tracker, Serial-7 dual-task test, doctor CSV export, and 5 interactive evidence tabs |
| **Activity & Sensor Robustness Lab** | [`/index.html`](https://souvikdevloper.github.io/motionlab-har/) | Real-time 6-class activity classification (`Walking`, `Upstairs`, `Downstairs`, `Sitting`, `Standing`, `Lying down`), 9-model comparison, confusion matrices, and seeded 3D rotation / Gaussian noise / dropout stress tests |

---

## 🌊 How Disease Stages Transform Movement & Longitudinal Tracking

<table>
  <tr>
    <td width="50%">
      <img src="docs/ppt_assets/anim_stage_waveforms.gif" alt="Animated Multi-Stage Gait Waveforms" width="100%" />
      <p align="center"><sub><b>Animated Signal Physics:</b> Smooth rhythmic stride (Stage 0) vs. asymmetric stride + 3–8 Hz freeze-band tremor (Parkinson's) vs. irregular stride timing under mental load (Cognitive Dual-Task).</sub></p>
    </td>
    <td width="50%">
      <img src="docs/ppt_assets/anim_baseline_tracker.gif" alt="Animated 16-Week Baseline Drift Timeline" width="100%" />
      <p align="center"><sub><b>Animated 16-Week Self-Referenced Tracker:</b> Single noisy walks never trigger panic alarms; persistent multi-week drift smoothly escalates from Watch → Check-up Advised.</sub></p>
    </td>
  </tr>
</table>

---

## 📊 Clinical & Sensor Benchmarks (Zero Data Leakage)

Every benchmark enforces **strict participant-independent or hospital-protocol holdouts** — zero windows from any test participant ever enter feature scaling, training, or threshold calibration.

### 1. Stage 0 — Wearable Activity & Clean-Walk Gatekeeper (`UCI HAR`, 30 Subjects, 10,299 Windows)
Our new **`SE-ResBiGRU-Attn`** embeds 3D vector magnitudes (`||a||`, `||ω||`) and temporal jerk inside the ONNX graph, making browser inference resilient to tilted phones and noisy pockets:

<div align="center">
  <img src="docs/ppt_assets/fig1_har_robustness.png" alt="UCI HAR 9-Model Accuracy and Perturbation Robustness" width="98%" />
</div>

| Model | Input | Clean Accuracy | Macro F1 | ±30° Rotation F1 | 0.5σ Heavy Noise F1 | ONNX Footprint |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Stacked LightGBM-SVM Ensemble** | 561 engineered features | **95.55%** | **95.42%** | — | — | Server / Python |
| RBF SVM | 561 engineered features | 94.91% | 94.77% | — | — | 3,867.6 KiB |
| Logistic Regression | 561 engineered features | 94.60% | 94.58% | — | — | 37.7 KiB |
| **SE-ResBiGRU-Attn (Physics + Aug)** | Raw 6-axis sensor window | **91.38%** | **91.29%** | **87.66% (+7.5 pp)** | **84.07% (+23.1 pp)** | **862.7 KiB** |
| CNN-LSTM (Original Deep Baseline) | Raw 6-axis sensor window | 91.35% | 91.26% | 80.22% | 60.98% | 117.3 KiB |

---

### 2. Stage 1 — Causal Pre-Freeze Early Warning (`UCI Daphnet`, 0.5–2.0 s Before Freeze Onset)
Using strictly past motion (`64 Hz` ankle, thigh, trunk accelerometers across 10 PD patients, 61,980 windows), models predict whether a Freezing-of-Gait episode starts **0.5–2.0 seconds ahead** under nested Leave-One-Participant-Out validation:

<div align="center">
  <img src="docs/ppt_assets/fig4_daphnet_biomarkers.png" alt="Daphnet Pre-Freeze Warning and Top Gait Biomarkers" width="98%" />
</div>

| Model | Evaluable Freeze Events Warned | Recall | False Alerts / Min | Median Lead Time |
| :--- | ---: | ---: | ---: | ---: |
| Logistic Regression (Baseline) | 8–14 / 211 | 3.8–6.6% | 0.28–0.66 | 1.05–1.25 s |
| Patch Transformer (5,929 params) | 20 / 211 | 9.5% | 0.81 | 1.27 s |
| **Multi-Scale Causal Dilated TCN-SE** | 24 / 211 | 11.4% | **0.42 (Lowest Neural FA)** | 1.12 s |
| Extra Trees (Matched 3-Fold Inner) | 46 / 211 | 21.8% | 0.71 | 1.03 s |
| **NeuroFoG Causal Super-Ensemble (95-feat)** | **52 / 211** | **24.6%** | 1.26 | **1.12 s** |

---

### 3. Stage 2 — Parkinson's Screening & Mild Stage Sensitivity (`PhysioNet GaitPDB`, 165 Subjects)
Extracting **68 plantar biomechanical & spectral features** across all 16 foot-force sensors (Center-of-Pressure excursion, heel-to-forefoot push-off ratio, bilateral Phase Coordination Index, and spectral regularity) lifts strict out-of-hospital AUROC by **+11.7 percentage points**:

<div align="center">
  <img src="docs/ppt_assets/fig2_gaitpdb_stages.png" alt="PhysioNet GaitPDB Parkinson's Screening and Stage Sensitivity" width="98%" />
</div>

| Model | Out-of-Hospital Protocol AUROC | 5-Fold Subject CV AUROC (95% CI) | Mild Stage 2.0 Sens. (`n=55`) | Stage 2.5 Sens. (`n=28`) | Stage 3.0 Sens. (`n=10`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original Repo Baseline (16-feat) | 0.745 | — | 63.6% (35/55) | 67.9% (19/28) | 70.0% (7/10) |
| Logistic Regression (68-feat L2) | 0.830 | 0.862 (`0.814–0.907`) | 65.5% (36/55) | 85.7% (24/28) | 70.0% (7/10) |
| **68-Biomarker LightGBM** | 0.833 | 0.857 (`0.812–0.912`) | **69.1% (38/55)** | 96.4% (27/28) | 90.0% (9/10) |
| **68-Biomarker Random Forest** | **0.862** | **0.890 (`0.845–0.936`)** | 67.3% (37/55) | **100.0% (28/28)** | **90.0% (9/10)** |
| **NeuroGait Super-Ensemble** | **0.861** | **0.881 (`0.835–0.928`)** | 63.6% (35/55) | **100.0% (28/28)** | 80.0% (8/10) |

---

### 4. Stage 3 — Cognitive Dual-Task Interference (`Ga` Serial-7) & Multi-Disease Screening (`GaitNDD`)

<div align="center">
  <img src="docs/ppt_assets/fig3_dualtask_ndd.png" alt="Cognitive Dual-Task Cost and Multi-Disease GaitNDD Screening" width="98%" />
</div>

- **Cognitive-Motor Dual-Task Walk (`PhysioNet Ga` Cohort, 27 Paired Walkers):** Under Serial-7 mental subtraction, stride-time variability surges **+47.7%** in neurological cases vs **+11.1%** in healthy controls (PCI dyscoordination **+23.5%** vs **-5.7%**), enabling **88.9% 5-fold accuracy (`0.857` AUROC, `0.913` F1)**.
- **Multi-Disease Neurodegenerative Screening (`PhysioNet GaitNDD`, 63 Subjects):** Achieves **`0.9561` AUROC** (`98.57%` Average Precision, `87.3%` accuracy), detecting **93.3%** of Parkinson's (`14/15`), **94.7%** of Huntington's cognitive-motor cases (`18/19`), and **76.9%** of ALS (`10/13`).

---

## ⚡ Quick Start & Local Demo

### Option A — Instant Live Web / Phone Demo (Zero Setup)
Open **[https://souvikdevloper.github.io/motionlab-har/warning.html](https://souvikdevloper.github.io/motionlab-har/warning.html)** on your phone or laptop!
> [!TIP]
> On Android Chrome or iOS Safari, tap **Install app / Add to Home Screen** to install **NeuroGait** as a standalone mobile health-tracker icon, then tap **Record 30 s walk (phone sensors)** to analyze your own live walking signal on-device!

### Option B — Run Locally in 10 Seconds
```bash
git clone https://github.com/souvikDevloper/motionlab-har.git
cd motionlab-har
python -m http.server 8000
```
*(On Windows, simply double-click **`Start NeuroGait.cmd`**!)*
- **NeuroGait Health Tracker & Smartwatch UI:** `http://localhost:8000/warning.html`
- **6-Class Activity & Robustness Lab:** `http://localhost:8000/`

<details>
<summary><b>🔬 Reproduce All Model Training, ONNX Exports, Charts & Final PowerPoint</b></summary>

```bash
# 1. Create virtual environment & install dependencies (Python 3.10+)
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Download & SHA-256 verify public clinical datasets into .local/ (git-ignored)
.venv\Scripts\python research/fetch_data.py daphnet .local/daphnet
.venv\Scripts\python research/fetch_data.py gaitpdb .local/gaitpdb

# 3. Train all SOTA benchmarks & export verified ONNX models
.venv\Scripts\python research/train_har_sota.py
.venv\Scripts\python research/train_fog_sota.py
.venv\Scripts\python research/train_neuro_stages.py
.venv\Scripts\python research/train_biomarker_engine.py

# 4. Regenerate 300-DPI charts, animated GIF diagrams & 14-slide PowerPoint deck
.venv\Scripts\python research/make_presentation_visuals.py
.venv\Scripts\python research/build_final_ppt.py

# 5. Run unit test suite
.venv\Scripts\python -m unittest discover -s research -p "test_*.py"
```
</details>

<details>
<summary><b>📂 Repository Structure</b></summary>

```text
motionlab-har/
├── index.html / app.js / styles.css       # Live 6-class HAR & sensor robustness workspace
├── warning.html / warning.js / warning.css # NeuroGait Early-Warning Health Tracker PWA + Watch UI
├── gait-features.js                       # Browser/Node 50 Hz IMU gait biomarker & baseline drift engine
├── predict-worker.js                      # WebAssembly ONNX Runtime worker (HAR + NeuroGait engines)
├── manifest.webmanifest / sw.js           # Installable PWA manifest & offline Service Worker
├── Start NeuroGait.cmd                    # 1-click Windows local demo launcher
├── NeuroGait_Early_Warning_Final_Presentation.pptx # 14-slide widescreen animated presentation
├── models/
│   ├── se_resbigru.onnx                   # Physics-informed SE-ResBiGRU-Attn HAR model (863 KiB)
│   ├── neuro_gait_biomarker.onnx          # Calibrated 6-biomarker NeuroGait stage/risk engine
│   └── cnn.onnx / lstm.onnx / cnn_lstm*.onnx
├── data/                                  # Verified held-out JSON benchmarks & replay windows
├── docs/
│   ├── assets/                            # Custom 3D brain, wearable & hero illustrations
│   └── ppt_assets/                        # 300-DPI benchmark plots & animated GIF diagrams
└── research/                              # Leak-free Python training, ONNX export, PPT builder & tests
```
</details>

---

## 📚 Data Credits & Scientific Attribution

1. **UCI HAR:** Reyes-Ortiz et al. (2013), *Human Activity Recognition Using Smartphones*, [DOI: 10.24432/C54S4K](https://doi.org/10.24432/C54S4K) · CC BY 4.0.
2. **UCI Daphnet FoG:** Roggen, Plotnik & Hausdorff, *Daphnet Freezing of Gait*, [DOI: 10.24432/C56K78](https://doi.org/10.24432/C56K78) · CC BY 4.0.
3. **PhysioNet GaitPDB:** Hausdorff et al., *Gait in Parkinson's Disease v1.0.0* (including Yogev et al. dual-task protocol), [DOI: 10.13026/C24H3N](https://doi.org/10.13026/C24H3N) · ODC-By 1.0.
4. **PhysioNet GaitNDD:** Hausdorff et al., *Gait Dynamics in Neuro-Degenerative Disease Database v1.0.0*, [DOI: 10.13026/C27G6C](https://doi.org/10.13026/C27G6C) · ODC-By 1.0.

---

## 👥 Project Team & Academic Mentorship

- **Team Members:** Souvik Ghosh · Soumen Maity · Saurav Singh · Rudra Narayan Chaudhuary · Ashish Kora · Arkojyoti Dey
- **Mentorship:** Under the guidance of **Prof. Soumen Mallik**
- **Institution:** Department of Computer Science and Technology, **Indian Institute of Engineering Science and Technology (IIEST), Shibpur**

---

<div align="center">
  <b>MotionLab · NeuroGait Early-Warning Wearable Intelligence</b><br/>
  <sub>Department of Computer Science &amp; Technology · IIEST Shibpur</sub>
</div>
