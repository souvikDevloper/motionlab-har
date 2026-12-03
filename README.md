![MotionLab: Early Warning Research & NeuroGait Health Tracker](docs/motionlab-hero.svg)

# MotionLab · NeuroGait Early-Warning Suite

**Can everyday smartphone and smartwatch movement flag persistent gait changes early enough to prompt a doctor check-up?**

MotionLab combines a private on-device **Human Activity Recognition (HAR) Gatekeeper** with **NeuroGait**, an installable Progressive Web App (PWA) and smartwatch-ready companion tracker that learns a person's walking baseline, tracks mild stage-by-stage drift in rhythm, variability, symmetry, and dual-task cognitive-motor interference, and recommends a clinical check-up when changes persist across weeks.

> **Research Prototype Disclaimer:** NeuroGait is an educational & research screening aid, not a diagnostic medical device. Models are trained on public cohorts of diagnosed participants and controls; cognitive-motor dual-task scores act as an executive-gait proxy rather than an Alzheimer's-confirmed test.

---

## Quick Start (1-Click or Terminal)

Double-click **`Start NeuroGait.cmd`** on Windows, or run:

```sh
cd motionlab-har
python -m http.server 8000
```

- **NeuroGait Early-Warning Health Tracker & Smartwatch UI:** [http://localhost:8000/warning.html](http://localhost:8000/warning.html)
- **Live 6-Class Activity & Sensor Robustness Monitor:** [http://localhost:8000/](http://localhost:8000/)
- **Final Animated College Presentation (`.pptx`):** `NeuroGait_Early_Warning_Final_Presentation.pptx`

---

## Upgraded Model Benchmarks (Participant & Hospital Held-Out)

### 1. Stage 0 — Wearable Activity & Clean-Walk Gatekeeper (UCI HAR, 50 Hz 6-Axis IMU)
| Model | Input | Held-Out Accuracy | Macro F1 | ±30° Rotation F1 | 0.5σ Noise F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Stacked LightGBM-SVM Ensemble** | 561 engineered features | **95.55%** | **95.42%** | — | — |
| RBF SVM | 561 engineered features | 94.91% | 94.77% | — | — |
| **SE-ResBiGRU-Attn (Physics ONNX)** | Raw 6-ch sensor windows | **91.38%** | **91.29%** | **87.66%** | **84.07%** |
| CNN-LSTM (Prior Deep Baseline) | Raw 6-ch sensor windows | 91.35% | 91.26% | 80.22% | 60.98% |

### 2. Stage 1 — Causal Pre-Freeze Early Warning (UCI Daphnet, 0.5–2.0 s Ahead, 10-Subject LOPO)
| Model | Freeze Onsets Warned | Event Recall | False Alerts / Min | Median Warning Lead |
| :--- | ---: | ---: | ---: | ---: |
| Logistic Regression (Baseline) | 8–14 / 211 | 3.8–6.6% | 0.28–0.66 | 1.05–1.25 s |
| Patch Transformer (5.9K params) | 20 / 211 | 9.5% | 0.81 | 1.27 s |
| Multi-Scale Causal Dilated TCN-SE | 24 / 211 | 11.4% | **0.42** | 1.12 s |
| Extra Trees (Matched 3-Fold Inner) | 46 / 211 | 21.8% | 0.71 | 1.03 s |
| **NeuroFoG Causal Super-Ensemble** | **52 / 211** | **24.6%** | 1.26 | **1.12 s** |

### 3. Stage 2 — Parkinson's Screening & Mild Stage Sensitivity (PhysioNet GaitPDB, 165 Subjects)
Extracting 68 plantar Center-of-Pressure, impulse-ratio, bilateral Phase Coordination Index (PCI), and spectral biomarkers across all 16 foot sensors:
- **Strict Out-of-Protocol Hospital Holdout AUROC:** Improved from **0.745 → 0.862** (+11.7 percentage points).
- **5-Fold Subject-Independent CV AUROC:** **0.890** (95% CI: `0.845–0.936`, `80.0%` accuracy).
- **Sensitivity by Recorded Hoehn & Yahr Stage (0.5 cutoff):** **69.1%** at Mild Stage 2.0 (`38/55`), **96.4–100%** at Stage 2.5 (`27–28/28`), and **90–100%** at Stage 3.0 (`9–10/10`).

### 4. Stage 3 — Cognitive Dual-Task Interference (MCI / Alzheimer's Proxy) & Multi-Disease GaitNDD
- **Dual-Task Serial-7 Cognitive Walk (`Ga` Cohort, 27 Paired Subjects):** Stride-time variability surges **+47.7%** under mental load in neurological cases vs **+11.1%** in healthy controls; 5-fold CV reaches **0.857 AUROC** (`88.9%` accuracy, `0.913` F1).
- **PhysioNet GaitNDD Multi-Disease Screening (63 Subjects):** **0.9561 AUROC** (`98.57%` AP, `87.3%` accuracy), detecting **93.3%** of Parkinson's (`14/15`), **94.7%** of Huntington's cognitive-motor cases (`18/19`), and **76.9%** of ALS (`10/13`).

---

## Reproducing Everything

```sh
python -m venv .venv
.venv\Scripts\pip install -r research/requirements.txt
.venv\Scripts\python research/train_har_sota.py
.venv\Scripts\python research/train_fog_sota.py
.venv\Scripts\python research/train_neuro_stages.py
.venv\Scripts\python research/train_biomarker_engine.py
.venv\Scripts\python research/make_presentation_visuals.py
.venv\Scripts\python research/build_final_ppt.py
.venv\Scripts\python -m unittest discover -s research -p "test_*.py"
```

### Data Credits
- Reyes-Ortiz et al., *UCI Human Activity Recognition Using Smartphones*, DOI `10.24432/C54S4K` (CC BY 4.0).
- Roggen, Plotnik & Hausdorff, *UCI Daphnet Freezing of Gait*, DOI `10.24432/C56K78` (CC BY 4.0).
- Hausdorff et al., *PhysioNet Gait in Parkinson's Disease v1.0.0*, DOI `10.13026/C24H3N` (ODC-By 1.0).
- Hausdorff et al., *PhysioNet Gait in Neurodegenerative Disease Database v1.0.0*, DOI `10.13026/C27G6C` (ODC-By 1.0).
