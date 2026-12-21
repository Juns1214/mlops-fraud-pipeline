# Nordlys Pay – Credit Card Fraud Detection MLOps Pipeline

MAI5023 MLOps final group project (Sunway University). This repository reorganises a
popular Kaggle notebook into a **reproducible, tested, tracked and monitored** MLOps
workflow for a fictional digital payment provider, **Nordlys Pay**.

> **Submission deadline:** _[to be confirmed]_ · **Group:** _[member names / IDs]_
> **Baseline notebook:** Gabriel Preda, *Credit Card Fraud Detection Predictive Models* (Kaggle) –
> see [`notebooks/README.md`](notebooks/README.md) for the acknowledgement and gap analysis.

---

## 1. What changed: before vs after

**Before (the notebook):**
`CSV → EDA → shuffled random split → 5 models → ROC-AUC printed in the notebook`

**After (this repository):**
`fetch → validate → time-based ingest → train ×3 (MLflow) → cost-based threshold → register champion → explain (SHAP) → batch inference → drift + performance monitoring → trigger → challenger retrain → gate → human-approved promotion`

| Requirement in the brief | How the pipeline meets it | Code |
|---|---|---|
| 1 New batches arrive regularly | Time-ordered production batches; every batch goes through the same validate → score → monitor path | `src/ingest.py`, `src/monitor.py` |
| 2 Fraud patterns change | Feature PSI/KS, key-feature, prediction, target, performance and cost drift per batch | `src/drift.py`, `src/monitor.py` |
| 3 Fraud is rare | PR-AUC, recall, precision, F1, FPR/FNR, confusion matrix, bootstrap CI; no accuracy | `src/metrics.py` |
| 4 FN and FP cost differently | Threshold minimises (missed fraud amount + €5 per review), subject to recall ≥ 0.70 | `src/threshold.py` |
| 5 Reproducible | Pinned deps, seeds, `params.yaml`, DVC (`dvc repro`), Dockerfile, CI rerun | repo root |
| 6 Data-quality checks | Pandera schema (columns, types, nulls, ranges, labels) + dataset checks; bad batches quarantined | `src/validate.py` |
| 7 Experiments tracked | MLflow runs (params, metrics, figures, models) + Model Registry with `champion` / `challenger` aliases | `src/train.py`, `src/retrain.py` |
| 8 Justified retraining | Rule-based trigger, challenger retraining, promotion gate, human approval and rollback | `src/trigger.py`, `src/retrain.py`, `src/promote.py` |

## 2. Tools and why each was chosen

| Tool | Role in this workflow | Why this one |
|---|---|---|
| **Git + GitHub** | Version control, collaboration | Standard; every change is traceable to a commit (also logged as an MLflow tag) |
| **DVC** | Pipeline orchestration (`dvc.yaml`) and data/artefact lineage (`dvc.lock`) | Re-runs only stages whose code/data/params changed; no server needed, works on Windows |
| **MLflow** | Experiment tracking and Model Registry | Logs params, metrics, figures and models; aliases let inference load `@champion` without code changes |
| **Pandera** | Data validation | Declarative schema in Python; reports every failure at once (`lazy=True`) |
| **SciPy (KS) + own PSI** | Drift statistics used by the trigger | Transparent, easy to test; PSI chosen as the decision statistic because KS is over-sensitive at ~25k rows |
| **Evidently** | Human-readable HTML drift reports | Rich per-feature visual evidence for reviewers |
| **SHAP** | Explainability for audit | Global and local reasons for fraud scores |
| **pytest** | Unit tests and evidence-consistency checks | 64 fast tests on synthetic data |
| **GitHub Actions** | CI on every push (tests on Python 3.11 & 3.13, full `dvc repro` rerun, Docker build) and a weekly scheduled monitoring run | Proof that another person (machine) can rerun the work; simulates batches arriving regularly |
| **Docker** | Pinned runtime | Same environment everywhere; built and tested in CI, so Docker Desktop is optional locally |

**No AutoML** is used: models and hyperparameters are set explicitly in `params.yaml`.

## 3. Quick start

Requires Python 3.10–3.13 and Git. Tested on Windows 11 (Python 3.13) and Linux (3.10/3.11).

```bash
git clone <repo-url>
cd mlops-fraud-pipeline

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt
```

**Get the data** (284,807 rows, 150 MB) – one of:
```bash
python -m src.fetch_data          # Zenodo copy (identical to Kaggle, no account needed), then Kaggle CLI
```
or download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
and put it in `data/raw/`.

**Run the whole pipeline** (about 10 minutes on a laptop CPU):
```bash
dvc repro                         # recommended: runs stages in order, skips unchanged ones
# or, without DVC:
python run_pipeline.py
```

**Reproducing the exact numbers.** The reported results were produced on Linux and are reproduced
exactly by GitHub Actions on every push (full pipeline rerun plus the same rerun inside the Docker
image). On Windows or macOS, run the Docker image for identical numbers:
```bash
docker build -t nordlys-fraud-pipeline .
docker run --rm -v "$PWD/reports:/app/reports" nordlys-fraud-pipeline
```
Running natively on Windows gives the same decisions (champion, all nine trigger outcomes, gate
results), but XGBoost's figures differ slightly because its Windows build computes splits with
different floating-point rounding (e.g. threshold 0.08 instead of 0.16, validation PR-AUC 0.829
instead of 0.823). Logistic regression and random forest are identical on both.

**Look at the results:**
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://127.0.0.1:5000
```
- `reports/monitoring/trigger_log.md` – decision for every batch
- `reports/retraining/retraining_summary.json` – challengers and gate results
- `reports/figures/` – all figures used in the report
- `reports/run_manifest.json` – exactly which data, settings, code and package versions produced the results
- `docs/MODEL_CARD.md` – intended use, performance and limitations of the champion

**Promote (human step) and roll back:**
```bash
python -m src.promote             # shows the pending request, changes nothing
python -m src.promote --approve   # challenger becomes champion
python -m src.promote --rollback  # undo
```

**Score a new file:**
```bash
python -m src.inference --input new_transactions.csv --output scored.csv
```

**Tests:** `python -m pytest`

## 4. Pipeline stages (`dvc dag`)

| Stage | Command | Main outputs |
|---|---|---|
| validate | `python -m src.validate` | `reports/data/raw_validation.json` |
| ingest | `python -m src.ingest` | `data/processed/{train,valid}.parquet`, `data/batches/prod_1..4.parquet` |
| imbalance | `python -m src.imbalance` | `reports/training/imbalance_comparison.json`, figure, MLflow experiment `imbalance-handling` |
| train | `python -m src.train` | MLflow runs, registered `nordlys-fraud-detector` v1 `@champion`, `models/` |
| cost_sensitivity | `python -m src.cost_sensitivity` | `reports/training/cost_sensitivity.{json,md}`, `reports/figures/cost_sensitivity.png` (threshold re-chosen at €1 / €2.50 / €5 per alert) |
| baseline_replica | `python -m src.baseline_replica` | `reports/training/baseline_replica.json` |
| explain | `python -m src.explain` | SHAP figures, `reports/training/explainability.json` |
| simulate_scenarios | `python -m src.simulate_batches` | `data/scenarios/scn_*.parquet` |
| monitor | `python -m src.monitor` | `reports/monitoring/*` (summary, decisions, log, drift tables, Evidently HTML) |
| retrain | `python -m src.retrain` | challenger versions in MLflow, `reports/retraining/retraining_summary.json` |
| manifest | `python -m src.manifest` | `reports/run_manifest.json` (data SHA-256, params hash, git commit, package versions) |
| *(manual)* promote | `python -m src.promote --approve` | alias change + `reports/retraining/promotion_log.json` |

All settings live in [`params.yaml`](params.yaml).

## 5. Data split (time-based, no shuffling)

| Slice | Rows | Frauds | Hours | Use |
|---|---:|---:|---|---|
| train | 142,403 | 269 | 0.0 – 23.5 | fit models (day 1) |
| valid | 42,721 | 99 | 23.5 – 35.1 | model selection, threshold, drift reference |
| prod_1 – prod_4 | ~24,920 each | 26 / 33 / 44 / 21 | 35.1 – 48.0 | production-like batches |

## 6. Key results (current run)

**Baseline replica** (`reports/training/baseline_replica.json`): the notebook's RandomForest gives ROC-AUC
**0.853** because it is computed from hard 0/1 predictions; the same model scored from probabilities
gives 0.910 (PR-AUC 0.753). With this project's time-based split and features it gives ROC-AUC
0.970 / PR-AUC 0.817.

**Experiments (validation slice, 99 frauds):**

| Model | PR-AUC | ROC-AUC | Threshold | Recall | Precision | Alerts | Cost (EUR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.833 | 0.971 | 0.99 | 0.869 | 0.528 | 163 | 6,161 |
| Random forest (notebook settings) | 0.822 | 0.982 | 0.42 | 0.859 | 0.766 | 111 | 5,902 |
| **XGBoost – champion v1** | 0.823 | 0.985 | **0.16** | 0.879 | 0.617 | 141 | **5,478** |

The champion is chosen by lowest validation business cost; PR-AUC differences of about 0.01 are within
noise with ~100 validation frauds.

**Cost assumption** (`reports/training/cost_sensitivity.md`): re-choosing the threshold at €1, €2.50 and €5
per alert (the range tested by Bahnsen et al., 2013) gives 0.16 every time; only the total cost
changes (€4,914 / €5,125 / €5,478).

**Imbalance handling** (`reports/training/imbalance_comparison.json`, XGBoost, mean of 3 seeds, validation):

| Strategy | Training rows | PR-AUC | Recall | Precision | Cost (EUR) |
|---|---:|---:|---:|---:|---:|
| No weighting | 142,403 | 0.808 ± 0.003 | 0.889 | 0.503 | 5,647 |
| **Mild class weight (×10) – used** | 142,403 | **0.830 ± 0.006** | 0.879 | 0.641 | 5,453 |
| Full class weight (×529) | 142,403 | 0.826 ± 0.005 | 0.872 | 0.637 | 5,455 |
| Random undersampling 1:10 | 2,959 | 0.825 ± 0.010 | 0.852 | 0.532 | 5,724 ± 146 |
| SMOTE 1:10 | 156,347 | 0.817 ± 0.002 | 0.835 | 0.715 | 5,395 |

Recall, precision and cost are at each strategy's own cost-based threshold. Mild class
weighting gives the best ranking quality (PR-AUC) and the highest recall among the low-cost
options. SMOTE is about 1% cheaper only because it catches fewer frauds, and it adds synthetic
PCA rows whose realism cannot be checked. Undersampling discards 98% of legitimate data and
is the least stable. At the default 0.5 cut-off, resampling mainly moves the decision boundary
(undersampling: recall 0.88, precision 0.42); the cost-based threshold already does that job
explicitly.

**Monitoring and trigger** (`reports/monitoring/trigger_log.md`):

| Batch | Type | Drifted features | PR-AUC | Recall | Decision | Expected |
|---|---|---:|---:|---:|---|---|
| prod_1 | natural | 10% | 0.734 | 0.77 | OK | – |
| prod_2 | natural | 10% | 0.820 | 0.85 | OK | – |
| prod_3 | natural | 14% | 0.830 | 0.82 | OK | – |
| prod_4 | natural | 14% | 0.634 | 0.71 | PERFORMANCE_ALERT | – |
| scn_normal | simulated | 10% | 0.734 | 0.77 | OK | OK |
| scn_amount_shift | simulated | 14% (log_amount PSI 0.62) | 0.758 | 0.77 | DRIFT_WARNING | DRIFT_WARNING |
| scn_concept_drift | simulated | 10% | 0.060 | 0.00 | PERFORMANCE_ALERT | PERFORMANCE_ALERT |
| scn_covariate_shift | simulated | 62% | 0.699 | 0.73 | RETRAIN | RETRAIN |
| scn_bad_quality | simulated | – | – | – | QUARANTINE | QUARANTINE |

**Retraining** (`reports/retraining/retraining_summary.json`): challengers were trained for prod_4,
scn_concept_drift and scn_covariate_shift. Only the concept-drift challenger passed the gate
(holdout PR-AUC 0.057 → 0.864) and is waiting for approval. The prod_4 and covariate-shift
challengers were **not** better than the champion, so the trigger correctly led to a review rather
than an automatic model swap.

## 7. Retraining trigger rule and why

| Signal | Rule | Status | Justification |
|---|---|---|---|
| Data validation fails | any schema or dataset check fails | QUARANTINE | never score corrupted data |
| Feature drift share | > 50% of 29 monitored features have PSI > 0.2 | RETRAIN | natural day-2 batches show 10–14% vs the validation reference; 50% is far outside normal |
| Feature drift share | ≥ 30% | DRIFT_WARNING | about 2× the natural level |
| Key feature (`log_amount`) | PSI > 0.2 | DRIFT_WARNING | amount drives the business cost directly |
| Score distribution | PSI > 0.25 | DRIFT_WARNING | model behaviour changing before labels arrive |
| PR-AUC | > 20% below validation baseline | PERFORMANCE_ALERT | wider than the brief's 10% example because single-batch PR-AUC is noisy (see 90% CI) |
| Recall | < 0.60 at the operating threshold | PERFORMANCE_ALERT | business minimum detection rate |
| Label guard | performance rules need ≥ 10 labelled frauds | – | avoids decisions from a handful of labels |

RETRAIN and PERFORMANCE_ALERT start challenger training. The challenger is promoted only if it
(1) is at least as good as the champion on the newest, unseen part of the triggering batch and
(2) loses at most 5% PR-AUC on the validation slice (no forgetting), **and** a person approves.

### Scheduled monitoring

`.github/workflows/monitoring.yml` reruns the pipeline every Monday (and on demand from the
**Actions → Scheduled monitoring → Run workflow** button). The run page shows the most severe
status, any batch alerts, the scenario self-test and whether a challenger is waiting for approval.

## 8. Limitations

- The dataset covers only **two days** in September 2013; time-based batches simulate operations
  but are not long-term production monitoring.
- Drift scenarios are **synthetic** modifications of prod_1 (clearly labelled `scn_`).
  The Fraud Detection Handbook simulated dataset linked in the brief was not used because it has a
  different schema (no V1–V28); see `notebooks/README.md`.
- Model selection and threshold calibration share the validation slice, so validation metrics may be
  slightly optimistic; the production batches are not used to train, choose or threshold the model, so they give an out-of-time estimate; their natural drift level was, however, used to set the drift trigger levels. A separate calibration slice
  was not used because it would leave only about 50 frauds for each decision.
- With 20–45 frauds per batch, per-batch PR-AUC and recall are noisy (prod_4's alert sits inside a
  wide confidence interval).
- Labels are assumed to arrive with each batch; in practice chargeback labels can take weeks.
- `hour` is learned from one day of training data and is excluded from drift monitoring.
- V1–V28 are anonymised PCA components, so explanations cannot be mapped to real-world attributes.
- MLflow runs locally with SQLite; a shared tracking server would be needed for a real team.

## 9. Repository layout

```
├── params.yaml              # all configuration
├── dvc.yaml / dvc.lock      # pipeline definition and lineage
├── run_pipeline.py          # DVC-free runner (reads the stage list from dvc.yaml)
├── requirements.txt, Dockerfile
├── .github/workflows/       # ci.yml (every push) and monitoring.yml (weekly scheduled monitoring)
├── src/                     # one module per pipeline stage, plus shared helpers:
│     data:        fetch_data, validate, ingest, features, simulate_batches
│     modelling:   models, train, threshold, cost_sensitivity, imbalance, baseline_replica, explain
│     monitoring:  inference, drift, monitor, trigger, retrain, promote, report_status
│     shared:      config, metrics, plots, tracking, manifest
├── tests/                   # pytest suite (test_<module>.py per area + evidence checks)
├── notebooks/               # original gpreda notebook + acknowledgement
├── reports/                 # generated evidence
│   ├── data/                #   raw validation, time split, scenario definitions
│   ├── training/            #   model comparison, champion, thresholds, imbalance, replica, cost sensitivity, SHAP
│   ├── monitoring/          #   trigger log and decisions, drift tables, Evidently report
│   ├── retraining/          #   challenger results and promotion log
│   ├── figures/             #   every figure used in the report
│   └── run_manifest.json    #   data hash, settings hash, git commit, package versions
└── docs/                    # model card, AI-use log, before/after workflow diagrams
```

## 10. Acknowledgements and AI use

- Dataset: Machine Learning Group, Université Libre de Bruxelles, via Kaggle.
- Baseline notebook: Gabriel Preda (Kaggle), see `notebooks/README.md`.
- Generative AI (Claude) was used to help design and write parts of the code and documentation;
  see `docs/AI_USE_LOG.md`. All outputs were run, tested and checked by the team.
