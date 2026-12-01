# MotionLab Early Warning Research

**Intended research goal:** learn whether repeatable changes in a person's usual gait can flag a reason for clinical assessment earlier. The present prototype provides two offline benchmarks, not a personal screening test. Do not upload patient data to the existing app or treat any benchmark result as a diagnostic output.

## The three questions must not share a label

| Question | Ground truth | Evidence in this repository |
| --- | --- | --- |
| Is a freezing episode about to begin? | An onset annotated in the recording of someone with Parkinson's | Daphnet, 0.5–2 seconds ahead. This is early warning of an event, **not** of disease onset. |
| Can a recording distinguish already-diagnosed Parkinson's cases from controls? | PhysioNet clinical group, with independently recorded motor stage for subgroup reporting | Insole-force benchmark with source-protocol holdouts, not portable to phone IMU. |
| Can a wearable flag changes before Parkinson's is clinically diagnosed? | A verified diagnosis after baseline, with adequate follow-up of people without the outcome | No qualifying data analyzed here. No clinical early-warning claim. |

Use Hoehn & Yahr only as a clinician-recorded **ordinal motor-stage** label. It does not measure time to onset. Depending on the scale version, stage 1 denotes unilateral involvement, stage 2 bilateral involvement without impaired balance, and stage 3 adds postural instability with physical independence. The modified scale includes stage 2.5. The present cohort has known cases at 2, 2.5 and 3; don't extrapolate to stage 1 or 4–5. UPDRS columns in the dataset are not automatically equivalent to the later MDS-UPDRS, and neither is a sensor input. See the [MDS H&Y task-force report](https://doi.org/10.1002/mds.20213), [MDS-UPDRS scale](https://pubmed.ncbi.nlm.nih.gov/19025984/), and [MDS prodromal research criteria](https://doi.org/10.1002/mds.27802).

An Alzheimer's study needs separate endpoints and data. The [Alzheimer's Association criteria](https://doi.org/10.1002/alz.13859) distinguish biological stage from clinical stage, including mild cognitive impairment and mild/moderate/severe dementia in the Alzheimer's continuum. A timed walk, gait score, or unspecified dementia label is not Alzheimer’s ground truth.

## Data and methods

1. **Daphnet:** Roggen, Plotnik and Hausdorff, [UCI Daphnet Freezing of Gait](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait), DOI [10.24432/C56K78](https://doi.org/10.24432/C56K78), CC BY 4.0. Use three 64 Hz accelerometers (ankle, thigh, trunk) and the authors' labels. An onset requires a transition from label 1 (experiment, no freeze, not necessarily walking) to label 2 (freeze). Each score uses only the previous 2 s, every 250 ms; the horizon is 0.5–2 s and the refractory period is 2 s. Too-late alerts are not credited. A known annotation gap censors outcome evaluation; the offline eligibility filter uses ground-truth history and **cannot be used on a live device**. Annotations themselves have boundary jitter. Score non-overlapping participants with nested leave-one-participant-out thresholds. Each outer threshold maximizes correctly warned inner-validation events subject to at most one false alert per eligible minute on inner validation data. That is a benchmark operating point, not an acceptable patient-facing alarm rate or guarantee on test data. Report recall of both all annotated events and evaluable events, lead time among hits, false alerts per eligible minute, and window AP against prevalence; AP is not a clinical precision estimate.
2. **GaitPDB:** Hausdorff et al., [PhysioNet Gait in Parkinson's Disease v1.0.0](https://physionet.org/content/gaitpdb/1.0.0/), DOI [10.13026/C24H3N](https://doi.org/10.13026/C24H3N), Open Data Commons Attribution v1.0. Verify checksums using the publisher’s manifest. Use the `_01` file only, keep 20 s from sample 300, estimate cadence-related stride/stance timing and load-normalized left/right timing/force summaries. Exclude invalid/incomplete recordings by signal criteria before splitting; report exclusions. The published cohort contains 93 cases and 73 controls. Stratify the reported out-of-study sensitivity by the metadata’s original Hoehn & Yahr stage, at a frozen 0.5 model-score cutoff. Do not train on group text, metadata, diagnosis/stage, age, body mass, filenames, clinical scores, or protocol IDs. Source-protocol shifts are not independent external-site validation and stages are not adjusted for cohort/treatment differences. Wilson intervals are descriptive, not uncertainty across hospitals. Stage is not a model output.
3. The existing UCI HAR workflow does *activity recognition*, not case/control classification. No pooling across sensor domains, no disease model for phone uploads, and no personal risk scores or data sent over the network by this research screen.

## Build the real prediagnosis study next

- **Go/no-go on data first.** Start Parkinson's only. Establish consent/approved data access and a clinical partner before collecting anything. Use `participant_id, device/placement, signal timestamps, enrollment, clinician-confirmed diagnosis date, last follow-up date, medication/visit context` in a governed environment. Require proof that baseline wear occurred before symptoms/diagnosis where applicable; assess 1–2 year lags against diagnosis coding delays. A candidate target is a clinician-confirmed first diagnosis within a fixed, preregistered 24-month horizon; right-censor inadequate follow-up rather than treating it as negative. Never use future sessions for baselines or normalization. Progression after diagnosis is its own repeated-measures study, taking medication state and visit timing into account.
- **Accessible comparators before large models.** Compare simple risk variables, interpretable gait features, and a personalized robust reference (e.g. median and MAD estimated only from prior valid bouts). Add a compact 1D CNN/TCN or time-series transformer only after a leak-proof benchmark. Compare whether the model improves sensitivity at matched false alerts per person-month, person-level AUPRC and calibration, and lead time. Report coverage, uncertainty, and performance by device, protocol, cohort and stage. Split on participant, time and preferably independent acquisition sites. Confounders include aging, pain/injury, fatigue, footwear, walking surface, phone placement, mobility aids, and medication; treat missing/low-quality signals as insufficient evidence.
- **Don't promise an alert without external validation.** Use a calibration period and persistent changes, not a single odd walk or heart-rate reading. Keep signal-quality checks, uncertainty/abstention, and adverse false-alarm monitoring central. Before a clinical or public-facing device, evaluate a locked model on the intended sensor and prospectively with clinicians. The prototype page accepts no patient input and generates no alerts.
- **Data paths.** [FDA WearGait-PD](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/weargait-pd-wearables-dataset-gait-parkinsons-disease-and-age-matched-controls) is a diagnosed/control wearable sensor check, not onset labels. [PPMI](https://www.ppmi-info.org/access-data-specimens/download-data) requires application and a data-use agreement; verify that wearable visits can be joined to later clinician-adjudicated outcomes before choosing it. [UK Biobank](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/) is an approved-access path. [Schalkamp et al.](https://doi.org/10.1038/s41591-023-02440-2) and [2026 gait analysis](https://doi.org/10.1007/s00702-026-03256-3) show signal before diagnosis records, not medical readiness. A [2026 cross-country validation](https://doi.org/10.1002/mds.70329) warns that late clinical coding can make already symptomatic cases appear prodromal and that performance may not transfer. For dementia, [NHATS](https://www.nhats.org/data-access/nhats) provides governed timed-walk data and probable dementia labels, not Alzheimer's-specific waveform labels.

## Reproduce

Use Python 3.11+ and the pinned packages. No model or participant records are hosted. Only aggregate research output is in `data/`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r research/requirements.txt
python research/fetch_data.py daphnet .local/daphnet
python research/fetch_data.py gaitpdb .local/gaitpdb
python research/early_warning.py .local/daphnet --archive .local/daphnet/daphnet.zip --out data/gait-warning.json
python research/case_control.py .local/gaitpdb --out data/gait-case-control.json
python -m unittest discover -s research -p 'test_*.py'
python -m http.server 8000
```

Open http://localhost:8000/warning.html or use the Early warning research link on the activity monitor. Raw source files stay under ignored `.local/`. Do not commit derived per-person clinical records.

## Matched-split transformer experiment

Run `research/train_transformer.py` for a direct Daphnet comparison. This is a separate experiment from the original nested leave-one-person-out classical results: each outer fold holds out one person, and each model uses the **same three** grouped inner folds for threshold selection. Keep the architecture, epochs and decision budget fixed before evaluating the outer folds. Do not compare the original Extra Trees numbers against a new transformer as if their inner calibration splits were identical.

The network receives only the previous 128 samples at 64 Hz, represented as three sensor magnitudes. It embeds 16 patches of eight samples with learned positions, uses one self-attention encoder block and mean pooling, and predicts the same 0.5–2 s future event. Normalization is fitted on training windows only. Training samples positives and negatives at a 1:5 ratio, so raw scores are not calibrated probabilities. The same target, windows, refractory period and evaluation metrics are used for Extra Trees. This tests the pipeline at one architecture/seed and one budget, not a general claim about all transformers or a clinical study.

```sh
# CPU environment used for the recorded experiment
python -m pip install -r research/requirements.txt
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python research/train_transformer.py .local/daphnet --archive .local/daphnet/daphnet.zip --out data/gait-transformer.json
```

In a compatible CUDA environment, the same script supports `--device cuda`; GPU/library changes can shift results. No particular GPU is required.
