# Model card – `nordlys-fraud-detector`

Governance summary of the champion model. Every figure comes from a file in `reports/`;
regenerate the evidence (`dvc repro`) before editing this card.

## 1. Model details

| Field | Value |
|---|---|
| Registered name | `nordlys-fraud-detector` (MLflow Model Registry) |
| Serving alias | `@champion` – version 1 after a fresh run (`reports/training/champion.json`) |
| Algorithm | XGBoost classifier, 400 trees, depth 4, learning rate 0.05, `scale_pos_weight` 10 |
| Selection rule | Lowest validation business cost among LR, RF and XGBoost (`reports/training/experiment_comparison.json`) |
| Operating threshold | **0.16** (minimum cost with recall ≥ 0.70 on validation) |
| Inputs | V1–V28, `log_amount`, `hour` (30 features; raw `Time` not used) |
| Output | Fraud score 0–1 → `REVIEW` if score ≥ 0.16, else `APPROVE` |
| Reproducibility | `reports/run_manifest.json` (data SHA-256, params hash, commit, package versions) |
| Owner | Nordlys Pay fraud ML team (MAI5023 group project) |

## 2. Intended use

**In scope:** batch scoring of card transactions to build a review queue for fraud analysts.
The score ranks transactions; a person makes the final decision.

**Out of scope:**
- automatic blocking or account actions without human review;
- real-time, per-transaction scoring (the pipeline is batch-based);
- other card issuers, countries or periods than the ULB September-2013 data, until retrained and re-validated;
- any use that needs a calibrated probability (the score is a ranking; `scale_pos_weight` shifts it upward).

## 3. Data

| Property | Value |
|---|---|
| Source | ULB Credit Card Fraud Detection (Kaggle `mlg-ulb/creditcardfraud`; identical copy on Zenodo 7395559) |
| Size | 284,807 transactions, 492 frauds (0.173%), two days |
| Split | Time-ordered: train 0–23.5 h (269 frauds), validation 23.5–35.1 h (99), production batches 35.1–48 h (124) |
| Validation | Pandera schema and dataset checks on the raw file and on every batch (`reports/data/raw_validation.json`) |
| Known issues | 0.38% exact duplicate rows (kept); V1–V28 are anonymised PCA components |

## 4. Performance

**Validation (used for model selection and threshold):** PR-AUC 0.823, ROC-AUC 0.985; at 0.16:
recall 0.879, precision 0.617, false-positive rate 0.13%, 141 alerts, cost €5,478
(missed fraud €4,773 + reviews €705).

**Production-like batches (not used to train, choose or threshold the model – an out-of-time estimate):**

| Batch | Rows | Frauds | PR-AUC (90% CI) | Recall | Precision | Alerts |
|---|---:|---:|---|---:|---:|---:|
| prod_1 | 24,920 | 26 | 0.734 (0.58–0.88) | 0.77 | 0.39 | 51 |
| prod_2 | 24,921 | 33 | 0.820 (0.70–0.92) | 0.85 | 0.47 | 59 |
| prod_3 | 24,921 | 44 | 0.830 (0.73–0.93) | 0.82 | 0.68 | 53 |
| prod_4 | 24,921 | 21 | 0.634 (0.46–0.79) | 0.71 | 0.37 | 41 |

Precision is lower in production than in validation because the fraud rate falls to
0.08–0.18% (validation 0.23%) while false alarms stay around 0.1% of transactions.

## 5. Explainability

Top SHAP features: V14, V4, V12, V22, hour, V10, V8, log_amount, V11, V21
(`reports/training/explainability.json`). A per-transaction explanation is produced for the
highest-scoring alert (`reports/figures/shap_local_top_alert.png`). Because V1–V28 are
anonymised, explanations show *which* inputs drove a score, not a business reason.

## 6. Monitoring and retraining

- Every batch: validation → scoring → feature, key-feature, prediction, target, performance
  and cost monitoring against the validation reference (`reports/monitoring/trigger_log.md`).
- Trigger states: OK, DRIFT_WARNING, PERFORMANCE_ALERT, RETRAIN, QUARANTINE (rules in README §7).
- A trigger starts challenger training; promotion needs the gate **and** human approval
  (`python -m src.promote --approve`), with rollback available.
- Scheduled monitoring runs weekly in GitHub Actions (`.github/workflows/monitoring.yml`).

## 7. Limitations and risks

- Two days of data only; synthetic scenarios stand in for long-term drift.
- Model selection and threshold calibration share the validation slice, so validation metrics
  may be slightly optimistic; the production batches are not used to train, choose or threshold the model, so they give an out-of-time estimate; their natural drift level was, however, used to set the drift trigger levels. A separate
  calibration slice was not used because it would leave only about 50 frauds for each decision.
- The threshold is sensitive to single high-value frauds (step in the validation cost curve at 0.16).
- The €5 review cost is an assumption; the threshold stays at 0.16 from €1 to €5 per alert, but the
  reported cost figures depend on it (`reports/training/cost_sensitivity.md`).
- With 20–45 frauds per batch, per-batch metrics are noisy (see confidence intervals).
- `hour` is learned from one day of training data.
- Labels are assumed to be available with each batch; real chargeback labels arrive with delay.

## 8. Fairness and privacy

The data contains no customer attributes, so group fairness cannot be assessed. In a real
deployment, alert rates should be checked across customer segments, and analysts should
review any blocked transaction.
