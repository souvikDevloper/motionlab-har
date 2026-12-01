![MotionLab: Early Warning Research. Public data. Held-out participants. Measured limits.](docs/motionlab-hero.svg)

# MotionLab

**Can a change in the way someone walks give us an earlier signal?** MotionLab starts with browser-based activity recognition, then tests two narrower questions on public wearable gait data. Its long-term goal is to study whether persistent changes from a personal baseline can flag a reason for clinical assessment.

**[Run locally](#run-locally) · [See the benchmark results](#what-the-data-showed) · [Read the study protocol](research/PROTOCOL.md) · [Download the original HAR training code](downloads/motionlab-har.zip)**

> **Research only.** The current experiments do not predict who will develop Parkinson’s or Alzheimer’s, assign a clinical stage, or generate personal alerts.

## What’s in the app

| Workspace | What it does | Input |
| :--- | :--- | :--- |
| **Activity monitor** | Runs pretrained activity classifiers in the browser; replays held-out examples, accepts sensor CSVs and visualizes the six activity scores. | UCI HAR phone accelerometer and gyroscope, 50 Hz |
| **Robustness lab** | Compares trained models under seeded noise, orientation shifts and missing samples. | Perturbed UCI HAR test windows |
| **Early warning research** | Shows held-out results for pre-freeze warning and a separate known-diagnosis benchmark, including performance by recorded motor stage. | UCI Daphnet body-worn accelerometers and PhysioNet GaitPDB foot-force recordings, evaluated separately |

Activity inference runs locally via ONNX Runtime Web. The early-warning dashboard displays offline aggregate benchmark results and does not accept personal health data.

## What the data showed

### 1. Warning before a gait-freezing episode

[UCI Daphnet](https://archive.ics.uci.edu/dataset/245/daphnet%2Bfreezing%2Bof%2Bgait) contains 17 recordings from 10 people with Parkinson’s. Using the previous two seconds of motion, the models predict whether an annotated freeze starts **0.5–2.0 seconds ahead**. Each participant is held out in turn. Warning cutoffs are selected inside the training folds with a target of at most one false alert per eligible minute.

| Model | Evaluable events warned | Median lead on hits | False alerts / eligible minute | Window AP |
| :--- | ---: | ---: | ---: | ---: |
| Logistic regression | 14 / 211 | 1.05 s | 0.66 | 5.73% |
| **Extra Trees** | **39 / 211** | **1.19 s** | 0.85 | **9.98%** |

The positive window rate was **1.97%**. The dataset had 237 annotated events, 211 of which had an eligible pre-event window. Even the stronger model missed most events and produced 219 false alerts over 258.25 eligible minutes. This was an annotation-gated retrospective benchmark, not a ready-to-use device alert. [Result JSON](data/gait-warning.json)

#### Does a transformer improve warning?

I trained a **5,929-parameter time-series transformer** in PyTorch on CPU. It embeds 16 short patches from the previous two seconds of motion and uses one self-attention block. For a fair comparison, Extra Trees and the transformer share the same outer participant holdouts, three grouped inner validation folds and false-alert target. The inner folds differ from the first table, so Extra Trees has a different cutoff here.

| Model | Evaluable events warned | False alerts / eligible minute | Median lead on hits | Window AP |
| :--- | ---: | ---: | ---: | ---: |
| **Extra Trees** | **46 / 211 (21.8%)** | **0.71** | 1.03 s | **9.98%** |
| Patch transformer | 20 / 211 (9.5%) | 0.81 | 1.27 s | 4.98% |

**Extra Trees is the stronger baseline in this run.** The transformer’s longer median lead applies only to the smaller set of events it detected. [Training code](research/train_transformer.py) · [Matched results](data/gait-transformer.json) · [Reproduction instructions](research/PROTOCOL.md#matched-split-transformer-experiment)

### 2. Known Parkinson’s cases vs controls

[PhysioNet GaitPDB](https://physionet.org/content/gaitpdb/1.0.0/) provided **165 evaluable participants**: 93 diagnosed cases and 72 controls. Each fold held out a complete source-study protocol. Mean out-of-protocol AUROC was **0.745** for logistic regression and **0.743** for Extra Trees.

| Recorded Hoehn & Yahr stage | Cases | Logistic positives | Extra Trees positives |
| :--- | ---: | ---: | ---: |
| 2 | 55 | 35 | 37 |
| 2.5 | 28 | 19 | 20 |
| 3 | 10 | 7 | 7 |

Counts use a fixed 0.5 model-score cutoff; stage was **never** a model input. There were no stage-1 or prediagnosis cases, and the insole model is not for phone or watch accelerometer uploads. [Result JSON and confidence intervals](data/gait-case-control.json)

### 3. Original phone activity benchmark

The original experiment trained **logistic regression, random forest, RBF SVM, 1D CNN, LSTM, CNN-LSTM, and augmented CNN-LSTM**. The browser uses the four exported neural models for six activities. The clean CNN-LSTM reached **91.35% accuracy** and **91.26% macro F1** on the held-out UCI HAR test participants. These numbers are for activity labels, not disease labels. [Model comparison CSV](downloads/comparison.csv)

## Run locally

```sh
git clone https://github.com/souvikDevloper/motionlab-har.git
cd motionlab-har
python -m http.server 8000
```

Open [localhost:8000](http://localhost:8000/) for the activity monitor or [localhost:8000/warning.html](http://localhost:8000/warning.html) for the research dashboard. Use a local server rather than opening the app files directly so the browser can load the models and results.

### Reproduce the early-warning benchmarks

```sh
python -m pip install -r research/requirements.txt
python research/fetch_data.py daphnet .local/daphnet
python research/fetch_data.py gaitpdb .local/gaitpdb
python research/early_warning.py .local/daphnet --archive .local/daphnet/daphnet.zip --out data/gait-warning.json
python research/case_control.py .local/gaitpdb --out data/gait-case-control.json
python -m unittest discover -s research -p 'test_*.py'
```

The download script retrieves the original public data; GaitPDB files are checked against the publisher’s checksum manifest. Raw recordings stay out of Git. The [protocol](research/PROTOCOL.md) defines eligibility, validation, and the limits of each experiment.

## Next study: before a first diagnosis

The next test needs **wearable recordings before diagnosis**, a **clinician-confirmed outcome**, and **adequate follow-up** for participants who were not diagnosed. Compare within-person gait changes with simple baselines at the same false-alert rate per person-month. Confirm results on an external cohort and the intended device before considering any phone or watch alert. Alzheimer’s would need its own clinical labels and study.

### Data credits

- Reyes-Ortiz et al., UCI Human Activity Recognition Using Smartphones. [DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K) · CC BY 4.0.
- Roggen, Plotnik and Hausdorff, UCI Daphnet Freezing of Gait. [DOI 10.24432/C56K78](https://doi.org/10.24432/C56K78) · CC BY 4.0.
- Hausdorff et al., PhysioNet Gait in Parkinson’s Disease v1.0.0. [DOI 10.13026/C24H3N](https://doi.org/10.13026/C24H3N) · Open Data Commons Attribution 1.0.
