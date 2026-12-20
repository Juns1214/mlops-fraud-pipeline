# 2. Stage by stage

How the pipeline works, one stage at a time, in the order it runs. For each stage:
**what** it does, **why** it exists, which **brief requirement** it answers (R1–R8, listed
below), the **numbers**, and the **evidence file** to cite. Decision numbers (D1, D2, …) point
to file 3, where the reasoning behind each choice is explained.

**The eight requirements in the brief (section 4):**
R1 new batches arrive regularly  
R2 fraud patterns change  
R3 fraud is rare  
R4 false negatives and false positives cost differently  
R5 reproducible  
R6 data-quality checks before training or inference  
R7 experiments tracked  
R8 retraining decisions justified  

```
fetch_data → validate → ingest → train ─┬→ cost_sensitivity
                          │             ├→ explain
                          │             ├→ imbalance
                          │             └→ baseline_replica
                          └→ simulate_scenarios → monitor → retrain → manifest
                                                              ↓
                                                (manual) promote / rollback
```

---

## Stage 0 – Configuration: `params.yaml`
**What:** One file holds every setting: split sizes, model hyperparameters, the €5 review cost,
drift and trigger thresholds, scenario settings.  

**Why:** Behaviour changes without code changes, and DVC reruns only the stages whose settings
changed. A reviewer sees every assumption in one place.  

**Requirement:** R5.

## Stage 1 – Get the data: `src/fetch_data.py`
**What:** For automated and credential-free reproduction, the pipeline downloads a byte-identical copy of the Kaggle file from Zenodo (record 7395559), verified by its MD5 checksum. Falls back to the Kaggle command-line
tool. Then checks that there are 284,807 rows and 492 frauds.  

**Why:** Anyone, including the GitHub Actions server, can get the exact same data without a
Kaggle login. An earlier attempt used an OpenML copy, but it has no `Time` column, so it could
not support the time-based split (D15).  

**Requirement:** R5.

## Stage 2 – Data validation: `src/validate.py` (Pandera)
**What:** Before anything else runs, the raw file is checked:

| Check | Rule | Raw data result |
|---|---|---|
| Columns | exactly the 31 expected columns, no extras | pass |
| Types | numeric; `Class` integer | pass |
| Missing values | none allowed | 0 missing |
| Ranges | `Amount` 0–50,000; `Time` within two days; V1–V28 within ±150 | pass |
| Labels | `Class` only 0 or 1 | pass |
| Row count | at least 1,000 | 284,807 |
| Duplicates | at most 2% | 0.38% (kept and reported) |
| Fraud rate | between 0.03% and 2% | 0.173% |

The same checks (labels optional) run on **every production batch**. A batch that fails is
**quarantined**: it is not scored and goes back to data engineering.  

**Why:** R6. Bad data should stop the pipeline, not quietly produce bad predictions. The
bounds are wide on purpose: they catch corrupted values (a unit or sign error) without
rejecting genuine outliers (D5).  

**Evidence:** `reports/data/raw_validation.json`; scenario `scn_bad_quality` (20 missing
values, 15 negative amounts, 15 impossible V10 values) → QUARANTINE; 10 unit tests in
`tests/test_validate.py`, one per kind of defect.

## Stage 3 – Time-based ingestion: `src/ingest.py`
**What:** Sorts transactions by `Time` and cuts them into slices. Nothing is shuffled.

| Slice | Rows | Frauds | Fraud rate | Hours | Used for |
|---|---:|---:|---:|---|---|
| train | 142,403 | 269 | 0.189% | 0.0–23.5 | fitting models (all of day 1) |
| valid | 42,721 | 99 | 0.232% | 23.5–35.1 | model choice, threshold, drift reference |
| prod_1 | 24,920 | 26 | 0.104% | 35.1–38.3 | production-like batch |
| prod_2 | 24,921 | 33 | 0.132% | 38.3–41.2 | production-like batch |
| prod_3 | 24,921 | 44 | 0.177% | 41.2–44.3 | production-like batch |
| prod_4 | 24,921 | 21 | 0.084% | 44.3–48.0 | production-like batch |

Data were split in time order by row share (50 percent training, 15 percent validation, 35 percent as four equal production batches) rather than by fixed clock windows, so that each production batch contains a comparable number of transactions

## Test batches and drift scenarios

### Where is the test set?

`prod_1`–`prod_4` are four held-out, time-ordered test batches. They are not used to train the model, choose the winning model, or select its threshold.

The champion model scores each batch first. We then use that batch’s fraud labels to measure performance, as if the labels had arrived later in a real fraud-detection workflow. This gives us four out-of-time tests instead of one test set.

The results also show performance changing over time: `prod_4` reaches **0.634 PR-AUC** and raises a `PERFORMANCE_ALERT`.

### Did we create the data ourselves?

We used two types of batches:

1. **Natural batches (`prod_1`–`prod_4`)**  
   These are real later transactions from the dataset. We did not alter them. They show how monitoring behaves on naturally occurring changes. Most batches were OK; `prod_4` raised the performance alert.

2. **Controlled drift scenarios (`simulate_scenarios`)**  
   We copied a real batch and deliberately changed it to test the monitoring system. Scenarios include larger transaction amounts (`amount_shift`), changed fraud patterns (`concept_drift`), and corrupted data that should be quarantined. Each scenario produced its expected alert or quarantine result.

We need both types: natural batches show how the system behaves on real data, while controlled scenarios confirm that it reacts when specific problems are introduced.

For the report, call these **“production-like batches replayed in time order”** and **“controlled, labelled drift injections.”** The dataset covers only about two days, so this demonstrates short-term changes, not seasonal or long-term drift.  

**Why:** R1 and brief section 10. The notebook shuffled the data, so its model trained on
transactions from the "future". A time split copies reality: learn from the past, score what
comes next (D3). The production batches are **not used to train the champion, choose it or set
its threshold**, so they give an out-of-time test of the fixed model. They are not independent
of everything: their natural drift level (10–14%) was used to set the drift trigger levels (D18),
and labelled batches are later reused as extra training data for challengers.  

**Evidence:** `reports/data/ingestion_summary.json`; tests that the split keeps every row and is in
time order.

## Stage 4 – Feature processing: `src/features.py`
## Features and scaling

### Features used by the models

The shared feature function:

- Keeps `V1`–`V28`.
- Creates `log_amount = log(1 + Amount)`.
- Creates `hour` from `Time`, then drops raw `Time`.

It is used for training, scoring, and monitoring, so the same feature definitions are applied throughout.

### Why these changes?

**`V1`–`V28`:** These are principal components created by the dataset owners from the original card features to protect customer confidentiality. They are combinations of the original features, not direct business measurements. PCA centres them around zero, but their spreads differ, so they are not necessarily all on the same scale.

**`log_amount`:** Transaction amounts range from very small to very large values. The log transformation compresses the large amounts so they have less influence on the model.

**`hour`:** Raw `Time` is the number of seconds since the dataset began, so its original values do not make sense for a new batch. We keep an hour-cycle feature and drop raw `Time`. This is relative to the dataset start, not necessarily the actual clock hour.

### How scaling works

Scaling is model-specific:

- **Logistic Regression:** Its scikit-learn pipeline applies `StandardScaler` before the model. The scaler learns its statistics from the training data only and is saved with the model. Validation, production-like, and scenario batches use those same training statistics; the scaler is not refitted on new data.
- **Random Forest and XGBoost:** These tree models do not need feature scaling. The XGBoost champion receives the features directly, without standardisation.

### Drift monitoring

Drift checks use the unscaled feature values. If every new batch were scaled using its own statistics, shifts in that batch could be hidden. Comparing each batch with the validation reference lets the monitoring checks detect changes.

### Explainability limitation

Because `V1`–`V28` are anonymised principal components, their business meaning is unknown. SHAP can show which components influenced a prediction, but it cannot tell us what real-world customer or transaction behaviour those components represent.

## Stage 5 – Training and tracking: `src/train.py` (MLflow)
**What:** Trains three models on the training slice. Each is one MLflow run that records its
hyperparameters, metrics at 0.5 and at its own operating threshold, figures (threshold curves,
confusion matrix), the model file, the git commit and the data hash.

| Model | Role | Val PR-AUC | Val ROC-AUC | Threshold | Recall | Precision | Alerts | Cost (EUR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | simple reference | 0.833 | 0.971 | 0.99 | 0.869 | 0.528 | 163 | 6,161 |
| Random forest | the notebook's own settings (100 trees, Gini) | 0.822 | 0.982 | 0.42 | 0.859 | 0.766 | 111 | 5,902 |
| **XGBoost** | **improved model → champion** | 0.823 | 0.985 | **0.16** | 0.879 | 0.617 | 141 | **5,478** |

The champion is chosen by **lowest validation business cost**, not by PR-AUC: the three PR-AUC
values differ by about 0.01, which is within noise when validation holds only 99 frauds (D7).
It is registered as `nordlys-fraud-detector` version 1 with the alias `champion`.  

**Requirement:** R7, R3; brief section 9 (baseline + at least two runs).  

**Evidence:** `reports/training/experiment_comparison.json`, `reports/training/champion.json`,
`reports/figures/pr_curves_validation.png`, `threshold_tradeoff_*.png`, `confusion_val_*.png`,
MLflow UI.

## Stage 6 – Threshold selection: `src/threshold.py`
**What:** Tries every threshold from 0.01 to 0.99. For each:
`cost = (amount of fraud missed) + (€5 × number of alerts)`. Picks the cheapest threshold that
still catches at least 70% of validation fraud.  

**Why:** R4. A missed fraud loses its full amount; a false alarm costs an analyst's time; 0.5 is
arbitrary (D8, D9).  

**Result (XGBoost):** threshold **0.16** → recall 0.879, precision 0.617, 141 alerts, cost €5,478
(missed fraud €4,773 + reviews €705). At 0.5 the same model costs €5,947 (recall 0.838,
precision 0.741, 112 alerts).  

**Worth discussing:** the cost curve drops sharply at 0.16 because one large fraud is caught just
below it. The threshold is therefore sensitive to single high-value frauds
(`threshold_tradeoff_xgboost.png`).

## Stage 6b – Cost sensitivity: `src/cost_sensitivity.py`
**What:** Keeps the champion model and re-chooses the threshold with the same rule at three
review costs: €1, €2.50 and €5 per alert (`cost_sensitivity.review_costs` in `params.yaml`). For
each it reports the threshold, recall, precision, alerts, cost, and the extra cost of simply keeping
the deployed 0.16.  

**Why:** €5 is an assumption (D8). Bahnsen et al. (2013) use the same cost rule with €2.50 as their
main value and test €1–€5, so this repeats their check on our data.  

**Result** (`reports/training/cost_sensitivity.md`, `reports/figures/cost_sensitivity.png`): the threshold
stays at **0.16** at €1, €2.50 and €5 (recall 0.879, precision 0.617, 141 alerts). Only the total
changes: €4,914, €5,125 and €5,478. Keeping 0.16 therefore costs nothing extra under any of the
three assumptions.  

**Worth discussing:** missed fraud (€4,773) is far larger than review cost (€141–€705), so within
the range tested by Bahnsen et al. the alert cost is too small to move the threshold. The decision
is robust to the €5 assumption; only the reported cost figure depends on it.  

**Limitation:** the champion model is not re-selected at each cost; only the threshold is.

## Stage 7 – Imbalance handling: `src/imbalance.py`
**What:** Compares five ways of handling 0.19% fraud on XGBoost, each with 3 random seeds, all
on the same time split. Resampling touches the training slice only. Each strategy is an MLflow
run in the experiment `imbalance-handling`.

| Strategy | Training rows | PR-AUC (mean ± SD) | Recall | Precision | Cost (EUR) |
|---|---:|---:|---:|---:|---:|
| No weighting | 142,403 | 0.808 ± 0.003 | 0.889 | 0.503 | 5,647 |
| **Mild class weight (×10) – used** | 142,403 | **0.830 ± 0.006** | 0.879 | 0.641 | 5,453 |
| Full class weight (×529) | 142,403 | 0.826 ± 0.005 | 0.872 | 0.637 | 5,455 |
| Random undersampling to 1:10 | 2,959 | 0.825 ± 0.010 | 0.852 | 0.532 | 5,724 ± 146 |
| SMOTE to 1:10 | 156,347 | 0.817 ± 0.002 | 0.835 | 0.715 | 5,395 |

(Mean over seeds 42, 7 and 2024; recall, precision and cost at each strategy's own cost-based
threshold. The registered champion in Stage 5 is the seed-42 run of the mild-weighting row, which
is why its numbers – PR-AUC 0.823, threshold 0.16, cost €5,478 – differ slightly from the mean.)  

**Result:** mild class weighting has the best PR-AUC and the highest recall among the low-cost
options. SMOTE is about 1% cheaper only because it catches fewer frauds. Undersampling trains on
2,959 rows and is the least stable. At the default 0.5 cut-off, undersampling gives recall 0.88
but precision 0.42: resampling mostly **moves the decision boundary**, which the cost-based
threshold already does explicitly (D10).  

**Why:** R3; the lecturer said any balancing method must be reported and justified.  

**Evidence:** `reports/training/imbalance_comparison.json` / `.csv`, `reports/figures/imbalance_comparison.png`.

## Stage 8 – Baseline replica: `src/baseline_replica.py`
**What:** Re-runs the notebook's Random Forest exactly as written, then fixes it step by step.

| Setup | ROC-AUC | PR-AUC | Recall at 0.5 |
|---|---:|---:|---:|
| A. Notebook as written (shuffled split, ROC-AUC from 0/1 labels) | 0.853 | – | 0.706 |
| B. Same model, scored from probabilities | 0.910 | 0.753 | 0.706 |
| C. Our time split and features | 0.970 | 0.817 | 0.848 |

Setup A reproduces the notebook's published 0.8529 exactly, which shows the replica is faithful.  

**Why:** It gives the "weaknesses of the original workflow" section numbers instead of opinions (D2).  

**Evidence:** `reports/training/baseline_replica.json`; MLflow experiment `baseline-notebook-replica`.

## Stage 9 – Explainability: `src/explain.py` (SHAP)
**What:** SHAP values for all 99 validation frauds plus 2,000 legitimate transactions. Top 10
features: V14, V4, V12, V22, hour, V10, V8, log_amount, V11, V21. Also a "why was this flagged"
chart for the highest-scoring transaction.  

**Why:** Audit support: a fraud team must be able to explain why a payment was stopped.  

Limitation: V1–V28 are anonymised, so SHAP shows *which* inputs mattered, not a business reason.  

**Evidence:** `reports/figures/shap_summary.png`, `shap_local_top_alert.png`, `reports/training/explainability.json`.

## Stage 10 – Scenario simulation: `src/simulate_batches.py`
**What:** Makes five labelled copies of prod_1 with controlled changes, to test that each rule
fires when it should (brief section 13 table).

| Scenario | Change made | Expected | Got |
|---|---|---|---|
| scn_normal | none | OK | OK |
| scn_amount_shift | Amount × 3 for every row | DRIFT_WARNING | DRIFT_WARNING |
| scn_concept_drift | fraud rows moved 75% toward normal behaviour (fraudsters adapting) | PERFORMANCE_ALERT | PERFORMANCE_ALERT |
| scn_covariate_shift | 17 of 28 PCA features shifted +1 standard deviation, all rows | RETRAIN | RETRAIN |
| scn_bad_quality | missing values, negative amounts, out-of-range values | QUARANTINE | QUARANTINE |

**Why:** Two days of data cannot show long-term drift, so controlled, clearly labelled scenarios
show each rule working (D12). They are never used to train the champion. The brief's link to the
Fraud Detection Handbook simulated dataset was not used because it has different columns
(no V1–V28) (D13; `notebooks/README.md`).

## Stage 11 – Monitoring: `src/monitor.py`, `src/drift.py` (PSI/KS + Evidently)
**What:** For every batch: validate → score with the champion loaded from the MLflow registry
(`models:/nordlys-fraud-detector@champion`) → compare with the validation slice:
- **feature drift:** PSI per feature (PSI > 0.2 = drifted); KS p-value kept for reference;
- **key-feature drift:** PSI of `log_amount`;
- **prediction drift:** PSI of the fraud-score distribution;
- **target drift:** fraud rate compared with the reference (0.232%);
- **performance drift:** PR-AUC (with a 90% bootstrap interval), recall, precision, F1, FPR;
- **business-impact drift:** total cost and cost per 1,000 transactions.
Also writes an Evidently HTML report per batch (one example is kept in the repository).

**Key design decision (worth a paragraph in the report, D11):** against the day-1 training data,
even healthy validation windows show 38–45% of features "drifting", because the PCA components
follow time-of-day patterns. Against the validation slice, which is closer in time, the natural
batches show only 10–14%. So the validation slice is the drift reference, and `hour` is
excluded from drift monitoring.

| Batch | Status | Drifted features | log_amount PSI | Score PSI | Frauds | Fraud rate | PR-AUC (90% CI) | Recall | Precision | Cost / 1k tx |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| prod_1 | OK | 10% | 0.02 | 0.07 | 26 | 0.104% | 0.734 (0.58–0.88) | 0.77 | 0.39 | €103.2 |
| prod_2 | OK | 10% | 0.02 | 0.08 | 33 | 0.132% | 0.820 (0.70–0.92) | 0.85 | 0.47 | €13.3 |
| prod_3 | OK | 14% | 0.00 | 0.05 | 44 | 0.177% | 0.830 (0.73–0.93) | 0.82 | 0.68 | €78.0 |
| prod_4 | **PERFORMANCE_ALERT** | 14% | 0.02 | 0.01 | 21 | 0.084% | 0.634 (0.46–0.79) | 0.71 | 0.37 | €36.7 |
| scn_amount_shift | DRIFT_WARNING | 14% | **0.62** | 0.08 | 26 | 0.104% | 0.758 | 0.77 | 0.38 | **€289.5** |
| scn_concept_drift | PERFORMANCE_ALERT | 10% | 0.02 | 0.07 | 26 | 0.104% | **0.060** | **0.00** | 0.00 | €245.7 |
| scn_covariate_shift | RETRAIN | **62%** | 0.02 | 0.25 | 26 | 0.104% | 0.699 | 0.73 | 0.70 | €98.4 |
| scn_bad_quality | QUARANTINE | – | – | – | – | – | – | – | – | – |

How to read it:
- **prod_4** is a real alarm on natural data: night hours, only 21 frauds, and a wide
  confidence interval (0.46–0.79). This is the "short-term variation" risk the brief asks about.
  
- **Concept drift is invisible to drift statistics** (10% drifted, the same as normal) but
  obvious from labels (recall 0). This is why performance monitoring is needed alongside drift.

  
- **The Amount ×3 scenario nearly triples cost per 1,000 transactions** although only a warning
  fires: business-cost monitoring catches what the drift share misses.

  
- Fraud rate in natural batches is 0.36–0.76× the reference, yet performance stays acceptable,
  so fraud rate is reported but does not trigger anything on its own.

**Requirement:** R1, R2, R6, R8; brief sections 9.7 and 12.  

**Evidence:** `reports/monitoring/trigger_log.md` (main table), `monitoring_summary.json`,
`trigger_decisions.json`, `drift_calibration.json`, `drift_tables/*.csv`,
`evidently/scn_covariate_shift.html`, `reports/figures/monitoring_*.png`.  

## Stage 12 – Retraining trigger: `src/trigger.py`

| Signal | Rule | Status | Justification |
|---|---|---|---|
| Data validation | any check fails | QUARANTINE | never score corrupted data |
| Feature drift share | > 50% of 29 monitored features with PSI > 0.2 | RETRAIN | natural level is 10–14%; 50% is far outside it |
| Feature drift share | ≥ 30% | DRIFT_WARNING | about twice the natural level |
| Key feature (`log_amount`) | PSI > 0.2 | DRIFT_WARNING | amount drives the business cost directly |
| Score distribution | PSI > 0.25 | DRIFT_WARNING | model behaviour changing before labels arrive |
| PR-AUC | > 20% below the validation baseline (0.823) | PERFORMANCE_ALERT | wider than the brief's 10% example because one batch's PR-AUC is noisy |
| Recall | < 0.60 at the operating threshold | PERFORMANCE_ALERT | business minimum detection rate |
| Label guard | performance rules need ≥ 10 labelled frauds | – | no decisions from a handful of labels |

Severity order: QUARANTINE > RETRAIN > PERFORMANCE_ALERT > DRIFT_WARNING > OK.
RETRAIN and PERFORMANCE_ALERT start a challenger; nothing is replaced automatically (D14).  

**Evidence:** 10 unit tests in `tests/test_trigger.py`, including "too few labelled frauds" and
"labels pending".

## Stage 13 – Challenger retraining and promotion gate: `src/retrain.py`
**What:** For each batch with RETRAIN or PERFORMANCE_ALERT:
1. split the batch by time: the older half becomes extra training data, the newest half is held out;
2. retrain XGBoost on train + earlier production batches + that older half (recent rows weighted ×5);
3. choose its threshold on the validation slice, with the same cost rule as the champion;
4. **gate:** the challenger must be at least as good as the champion on the held-out half **and**
   lose no more than 5% PR-AUC on the validation slice (no forgetting old fraud patterns);
5. register it in MLflow; the best passing challenger gets the alias `challenger`.

| Trigger batch | Holdout frauds | Champion PR-AUC | Challenger PR-AUC | Gate |
|---|---:|---:|---:|---|
| prod_4 (natural, PERFORMANCE_ALERT) | 11 | 0.524 | 0.496 | failed – keep champion |
| scn_concept_drift (PERFORMANCE_ALERT) | 12 | 0.057 | 0.864 | **passed** → recommended |
| scn_covariate_shift (RETRAIN) | 12 | 0.835 | 0.835 | failed – champion already robust |

**How to read this:** the trigger starts a **review**, not an automatic swap. Two of three alarms
did not justify a new model: prod_4 was short-term variation with few labels, and the covariate
shift did not actually hurt XGBoost (drift is not the same as degradation). Only real concept
drift produced a better model.  

**Evidence:** `reports/retraining/retraining_summary.json`; MLflow registry versions; tests in
`tests/test_retrain.py`.

## Stage 14 – Promotion and rollback: `src/promote.py` (manual)
**What:** A person runs `python -m src.promote --approve`. The `champion` alias moves to the
challenger, the old model becomes `previous-champion`, and the decision is logged with user,
time and reason (`reports/retraining/promotion_log.json`). `--rollback` undoes it. Scoring picks
up the new model from the registry with no code change.  

**Why:** Human-in-the-loop governance for a financial decision system; rollback is a standard
production-readiness test (D14).

## Stage 15 – Run manifest: `src/manifest.py`
**What:** The last stage writes `reports/run_manifest.json`: data SHA-256 (matches the Kaggle file),
`params.yaml` hash, `dvc.lock` hash, git commit, Python version, platform, and the installed vs
pinned version of every package (all match).  

**Why:** R5. Proof of exactly what produced the evidence.

## Reproducibility and automation layer
- **`requirements.txt`**: every package pinned; checked to install on Windows with Python 3.13 and 3.11.
- **DVC** (`dvc.yaml`, `dvc.lock`): `dvc repro` reruns everything and records data/output hashes.
- **`run_pipeline.py`**: the same stages without DVC.
- **Docker** (`Dockerfile`): pinned Python 3.11 runtime, built and tested in CI.
- **GitHub Actions – CI** (`.github/workflows/ci.yml`), on every push: tests on Python 3.11 and 3.13,
  full pipeline rerun from scratch, evidence consistency tests, Docker build.
- **GitHub Actions – Scheduled monitoring** (`.github/workflows/monitoring.yml`): every Monday
  09:23 Malaysia time and on demand; publishes the overall status, any alerts, a scenario
  self-test and the trigger table on the run page.
- **Model card** (`docs/MODEL_CARD.md`): intended use, out-of-scope use, data, performance,
  limitations, monitoring.
- **Tests:** 64 automated tests (validation, ingestion, metrics, threshold, cost sensitivity, imbalance training,
  inference, drift, trigger, retraining, manifest, status report, evidence consistency).
- A clean rerun on GitHub's servers reproduced every number in `reports/` (only training times differed).
