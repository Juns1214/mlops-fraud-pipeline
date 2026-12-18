# Monitoring and retraining-trigger log

Champion: **xgboost v1**, operating threshold **0.16**, validation PR-AUC baseline **0.823**.

Rules: retrain if > 50% of monitored features drift (PSI > 0.2); warning if >= 30%, if a key feature drifts, or if score PSI > 0.25; performance alert if PR-AUC drops > 20% or recall < 0.6 (only with >= 10 labelled frauds).

Target drift (fraud rate vs the reference 0.232%) and cost per 1,000 transactions are reported for every batch but do not trigger on their own: with 20-45 frauds per batch the rate moves a lot by chance, and a change in fraud rate alone does not mean the model is failing.

| Batch | Type | Expected | Status | Drifted features | log_amount PSI | Score PSI | Frauds | Fraud rate (x ref) | PR-AUC (90% CI) | Recall | Precision | Cost (EUR) | Cost / 1k tx | Reasons |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| prod_1 | natural | - | **OK** | 10% | 0.02 | 0.07 | 26 | 0.104% (0.45x) | 0.734 (0.58-0.88) | 0.77 | 0.39 | 2572 | 103.2 | all evaluated signals within thresholds |
| prod_2 | natural | - | **OK** | 10% | 0.02 | 0.08 | 33 | 0.132% (0.57x) | 0.820 (0.70-0.92) | 0.85 | 0.47 | 331 | 13.3 | all evaluated signals within thresholds |
| prod_3 | natural | - | **OK** | 14% | 0.00 | 0.05 | 44 | 0.177% (0.76x) | 0.830 (0.73-0.93) | 0.82 | 0.68 | 1945 | 78.0 | all evaluated signals within thresholds |
| prod_4 | natural | - | **PERFORMANCE_ALERT** | 14% | 0.02 | 0.01 | 21 | 0.084% (0.36x) | 0.634 (0.46-0.79) | 0.71 | 0.37 | 915 | 36.7 | PR-AUC 0.634 is 23% below baseline 0.823 (> 20%) |
| scn_normal | simulated | OK | **OK** | 10% | 0.02 | 0.07 | 26 | 0.104% (0.45x) | 0.734 (0.58-0.88) | 0.77 | 0.39 | 2572 | 103.2 | all evaluated signals within thresholds |
| scn_amount_shift | simulated | DRIFT_WARNING | **DRIFT_WARNING** | 14% | 0.62 | 0.07 | 26 | 0.104% (0.45x) | 0.758 (0.62-0.89) | 0.77 | 0.38 | 7215 | 289.5 | key feature log_amount PSI 0.62 > 0.2 |
| scn_concept_drift | simulated | PERFORMANCE_ALERT | **PERFORMANCE_ALERT** | 10% | 0.02 | 0.07 | 26 | 0.104% (0.45x) | 0.060 (0.04-0.10) | 0.00 | 0.00 | 6122 | 245.7 | PR-AUC 0.060 is 93% below baseline 0.823 (> 20%); recall 0.00 < floor 0.6 |
| scn_covariate_shift | simulated | RETRAIN | **RETRAIN** | 62% | 0.02 | 0.25 | 26 | 0.104% (0.45x) | 0.699 (0.54-0.85) | 0.73 | 0.70 | 2453 | 98.4 | 62% of monitored features drifted (> 50%); score distribution PSI 0.25 > 0.25 |
| scn_bad_quality | simulated | QUARANTINE | **QUARANTINE** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | data validation failed: 3 schema error group(s) |

A RETRAIN or PERFORMANCE_ALERT status starts challenger training (`src/retrain.py`); the challenger replaces the champion only if it passes the promotion gate **and** a person approves (`python -m src.promote --approve`).
