# Stage-by-stage notes (plain English)

For teammates writing the report: what each stage does, why it exists, which brief
requirement it answers, and where its evidence is. You do not need to run the code
to use these notes. All numbers come from the committed `reports/` folder.

---

## 0. Configuration – `params.yaml`
**What:** One file holds every setting: split sizes, model hyperparameters, review cost,
drift and trigger thresholds, scenario settings.
**Why:** Changing behaviour never needs a code change, and DVC re-runs only the stages
whose parameters changed. Reviewers can see every assumption in one place.
**Brief link:** requirement 5 (reproducible), section 9 (reproducibility instructions).

## 1. Data fetch – `src/fetch_data.py`
**What:** Puts `creditcard.csv` in `data/raw/`. It downloads from Zenodo record 7395559 (byte-identical to the Kaggle file, verified by MD5), then falls back to the Kaggle CLI.
It checks that 284,807 rows and 492 frauds are present.
**Why:** A teammate or the CI server can get the data without manual steps.

## 2. Data validation – `src/validate.py` (Pandera)
**What:** Checks the raw file before anything else runs:
- all 31 expected columns present, no extra columns (`strict=True`);
- numeric types, no missing values;
- value ranges: `Amount` 0–50,000, `Time` within two days, V1–V28 within ±150;
- `Class` only 0 or 1;
- dataset checks: at least 1,000 rows, duplicates ≤ 2% (observed 0.38%), fraud rate 0.03%–2% (observed 0.173%).
The same checks run on every production batch (labels optional). A failing batch is
**quarantined** and never scored.
**Why:** Requirement 6. Bad data should stop the pipeline, not silently produce bad predictions.
**Evidence:** `reports/validation/raw_validation.json`; scenario `scn_bad_quality` (20 missing
values, 15 negative amounts, 15 impossible V10 values) → `QUARANTINE`; 10 unit tests in
`tests/test_validate.py`, one per kind of defect.

## 3. Ingestion – `src/ingest.py`
**What:** Sorts transactions by `Time` and cuts them into train (first 50%, all of day 1),
validation (next 15%) and four production batches (last 35%).
**Why:** Requirement 1 and brief section 10. The notebook shuffled the data, so the model
trained on transactions from the "future". A time split mimics reality: train on the
past, score what comes next.
**Evidence:** `reports/ingestion_summary.json`; tests that the split keeps every row and is
time-ordered.

| Slice | Rows | Frauds | Hours |
|---|---:|---:|---|
| train | 142,403 | 269 | 0.0–23.5 |
| valid | 42,721 | 99 | 23.5–35.2 |
| prod_1 | 24,920 | 26 | 35.2–38.3 |
| prod_2 | 24,921 | 33 | 38.3–41.2 |
| prod_3 | 24,921 | 44 | 41.2–44.3 |
| prod_4 | 24,921 | 21 | 44.3–48.0 |

## 4. Feature processing – `src/features.py`
**What:** `log_amount = log(1 + Amount)` and `hour = hour of day` from `Time`. Raw `Time` is
dropped. The same function is used in training, inference and monitoring.
**Why:** Raw `Time` only counts seconds since the file started, which means nothing for a new
batch. One shared function prevents training/serving skew.

## 5. Training and tracking – `src/train.py`, `src/models.py` (MLflow)
**What:** Trains three models on the training slice and logs each one as an MLflow run
(hyperparameters, metrics at 0.5 and at the chosen threshold, threshold curves, confusion
matrix, the model file, git commit, data hash). The champion is registered as
`nordlys-fraud-detector` version 1 with the alias `champion`.
- Logistic regression (scaled, class-balanced) – simple reference
- Random forest with the **notebook's own settings** – the baseline
- XGBoost – improved model

**Champion rule:** lowest validation business cost at each model's own threshold. PR-AUC is
still reported, but the three values (0.833 / 0.822 / 0.823) differ by about 0.01, which is
within noise when validation has only 99 frauds.
**Why:** Requirement 7 and section 9 (≥ 2 runs, tracked parameters, metrics and artefacts).
**Evidence:** `reports/experiment_comparison.json`, `reports/champion.json`,
`reports/figures/pr_curves_validation.png`, `threshold_tradeoff_*.png`, `confusion_val_*.png`,
MLflow UI.

## 5b. Imbalance handling – `src/imbalance.py`
**What:** Compares five ways of handling 0.19% fraud on XGBoost, each with 3 seeds, all on the
same time split: no weighting, mild class weight (×10), full class weight (×529), random
undersampling to 1:10, and SMOTE to 1:10. Resampling touches the training slice only.
Each strategy is an MLflow run in the experiment `imbalance-handling`.
**Result:** mild class weighting has the best PR-AUC (0.830 ± 0.006), so it is the
setting used in training. SMOTE is about 1% cheaper (€5,395 vs €5,453) only because it
catches fewer frauds (recall 0.835 vs 0.879). Undersampling trains on just 2,959 rows and
varies most between seeds (cost SD €146).
**Why:** The lecturer said any balancing method must be reported and justified. This also
shows that resampling mostly shifts the decision boundary, which the cost-based threshold
already handles explicitly.
**Evidence:** `reports/imbalance_comparison.json` / `.csv`, `reports/figures/imbalance_comparison.png`.

## 6. Threshold selection – `src/threshold.py`
**What:** Tries thresholds 0.01–0.99. For each one, cost = (amount of fraud missed) +
(€5 × number of alerts). Picks the cheapest threshold that still catches at least 70% of
validation fraud.
**Why:** Requirement 4. A missed fraud loses its full amount, while a false alarm costs an
analyst's review time. 0.5 is arbitrary.
**Result (XGBoost):** threshold **0.16** → recall 0.879, precision 0.617, 141 alerts, cost
€5,478. At 0.5 the cost is €5,947, with recall 0.838 and precision 0.741.
**Point to discuss:** the cost curve jumps at 0.16 because one large fraud is caught just
below it, so the threshold is sensitive to single high-value cases (see
`threshold_tradeoff_xgboost.png`).

## 7. Baseline replica – `src/baseline_replica.py`
**What:** Re-runs the notebook's RandomForest exactly as written, then fixes it step by step.

| Setup | ROC-AUC | PR-AUC |
|---|---:|---:|
| A. Notebook as written (random split, ROC-AUC from hard 0/1 labels) | 0.853 | – |
| B. Same model, metrics from probabilities | 0.910 | 0.753 |
| C. This project's time split and features | 0.971 | 0.817 |

Setup A reproduces the notebook's published 0.8529 exactly, which shows the replica is faithful.
**Why:** Gives the "original workflow weaknesses" section real numbers instead of opinions.

## 8. Explainability – `src/explain.py` (SHAP)
**What:** SHAP values on all 99 validation frauds plus 2,000 legitimate transactions. Top
features: V14, V4, V12, V22, hour, V10, V8, log_amount, V11, V21. Also saves a "why was
this flagged" waterfall chart for the highest-scoring transaction.
**Why:** Audit support. A fraud team must be able to explain why a customer was blocked.
**Evidence:** `reports/figures/shap_summary.png`, `shap_local_top_alert.png`, `reports/explainability.json`.

## 9. Scenario simulation – `src/simulate_batches.py`
**What:** Makes five labelled copies of prod_1 to test the trigger (brief section 13 table).

| Scenario | Change | Expected | Got |
|---|---|---|---|
| scn_normal | none | OK | OK |
| scn_amount_shift | Amount × 3 | DRIFT_WARNING | DRIFT_WARNING |
| scn_concept_drift | fraud rows moved 75% toward normal behaviour | PERFORMANCE_ALERT | PERFORMANCE_ALERT |
| scn_covariate_shift | 17 of 28 PCA features shifted +1 SD | RETRAIN | RETRAIN |
| scn_bad_quality | nulls, negative amounts, out-of-range values | QUARANTINE | QUARANTINE |

**Why:** Two days of data cannot show long-term drift, so controlled scenarios prove each
rule fires when it should. They are clearly labelled `scn_` and never used to train the champion.

## 10. Monitoring – `src/monitor.py`, `src/drift.py` (PSI/KS + Evidently)
**What:** For every batch: validate → score with `models:/nordlys-fraud-detector@champion`
→ compare with the validation slice:
- **feature drift:** PSI per feature (> 0.2 = drifted); KS p-value reported for reference;
- **key-feature drift:** PSI of `log_amount`;
- **prediction drift:** PSI of the fraud-score distribution;
- **target drift:** fraud rate;
- **performance drift:** PR-AUC (with a 90% bootstrap interval), recall, precision, F1, FPR;
- **business-impact drift:** total cost and cost per 1,000 transactions.
It also writes an Evidently HTML report per batch.

**Key design decision (worth a paragraph in the report):** compared with the day-1
training data, even healthy validation windows show 38–45% of features "drifting", because
the PCA components follow time-of-day patterns. Compared with the validation slice (closer
in time), natural batches show only 10–14%. So the validation slice is the drift reference,
and `hour` is excluded from drift monitoring. Evidence: `reports/monitoring/drift_calibration.json`.

**Target and business-impact drift:** natural batches have 0.36–0.76× the validation fraud rate
(0.232%), but performance stays acceptable, so fraud rate is reported rather than used as a trigger.
Cost per 1,000 transactions is more telling: the Amount ×3 scenario raises it from about €103 to
€289, and concept drift raises it to €245, even though feature drift alone flags only a warning
for the first and nothing for the second. This is why business cost is monitored alongside drift
statistics (`reports/figures/monitoring_target_and_cost.png`).
**Evidence:** `reports/monitoring/trigger_log.md` (main table), `monitoring_summary.json`,
`drift_tables/*.csv`, `evidently/scn_covariate_shift.html`, figures `monitoring_*.png`.

## 11. Retraining trigger – `src/trigger.py`
Rules and justification: README section 7. Ten unit tests cover each case, including "too few
labelled frauds" and "labels pending".

## 12. Challenger retraining and promotion gate – `src/retrain.py`
**What:** For each batch with RETRAIN or PERFORMANCE_ALERT:
1. split the batch by time: the older half becomes extra training data, and the newest half is
   held out;
2. retrain XGBoost on train + earlier production batches + that older half (recent rows
   weighted ×5);
3. choose its threshold on the validation slice;
4. gate: the challenger must be at least as good as the champion on the held-out half **and**
   lose no more than 5% PR-AUC on the validation slice (no forgetting old fraud patterns);
5. register it in MLflow; the best passing challenger gets the alias `challenger`.

| Trigger batch | Holdout frauds | Champion PR-AUC | Challenger PR-AUC | Gate |
|---|---:|---:|---:|---|
| prod_4 (natural, PERFORMANCE_ALERT) | 11 | 0.524 | 0.496 | failed – keep champion |
| scn_concept_drift (PERFORMANCE_ALERT) | 12 | 0.057 | 0.864 | **passed** → recommended challenger |
| scn_covariate_shift (RETRAIN) | 12 | 0.835 | 0.835 | failed – champion already robust |

**How to read this:** the trigger starts a *review*, not an automatic swap. Two of the three
alarms did not justify a new model: prod_4 was short-term variation with few labels, and the
covariate shift did not actually hurt XGBoost. Only real concept drift led to a better model.
This answers the brief's question about false alarms and overreacting.

## 13. Promotion and rollback – `src/promote.py`
**What:** A person runs `python -m src.promote --approve`. The champion alias moves to the
challenger, the old model becomes `previous-champion`, and the decision is logged with user,
time and reason. `--rollback` undoes it. Inference picks up the new model straight from the
registry without code changes.
**Why:** Human-in-the-loop governance for a financial decision system.

## 14. Reproducibility layer
- `requirements.txt` pins every package, checked to install on Windows with Python 3.13 and 3.11.
- `dvc.yaml` and `dvc.lock`: `dvc repro` reruns everything; the lock file stores data and output hashes.
- `run_pipeline.py`: the same steps without DVC.
- `Dockerfile`: pinned Python 3.11 runtime.
- `.github/workflows/ci.yml`: on every push, tests run on Python 3.11 and 3.13, the full pipeline
  reruns from scratch, the results are checked against the committed evidence, and the Docker
  image is built and tested.
- `reports/run_manifest.json`: written at the end of every run with the data SHA-256, params hash,
  git commit, Python version and the installed version of every pinned package.
- `.github/workflows/monitoring.yml`: weekly scheduled run (plus a manual button) that rebuilds the
  pipeline and publishes the monitoring decision on the run page.
- `docs/MODEL_CARD.md`: intended use, performance, limitations and monitoring of the champion.
- Seeds are fixed. Rerunning `dvc repro` gave identical validation metrics.
