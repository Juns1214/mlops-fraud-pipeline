# Handover pack for the report writers

**Deadline:** _[to be confirmed]_ · **Report length:** 4,000–5,000 words · **Demo:** 8–10 minutes

Read in this order:
1. this file – what to write in each section and which evidence to use;
2. [`STAGE_NOTES.md`](STAGE_NOTES.md) – plain-English explanation of every stage, with the numbers;
3. [`../README.md`](../README.md) – results tables and the trigger rule;
4. [`../reports/monitoring/trigger_log.md`](../reports/monitoring/trigger_log.md) – the decision table;
5. [`MODEL_CARD.md`](MODEL_CARD.md) – one-page governance summary of the model (useful for sections 6, 8 and 9);
6. [`REFLECTION_TEMPLATE.md`](REFLECTION_TEMPLATE.md) – structure for each member's reflection.

Everything quoted below is in the repository, so every number in the report can be traced
to a file. If the pipeline is rerun, `tests/test_evidence.py` checks that the key claims still hold.

---

## 1. Report section map (brief section 15)

| # | Section | Suggested words | What to cover | Evidence to cite |
|---|---|---:|---|---|
| 1 | Introduction | 350 | Nordlys Pay (fictional digital payment provider) moving a notebook model into operation; link to the learning objective "reorganise workflows by employing MLOps tools to address new requirements or constraints". | Brief §1–3 |
| 2 | Dataset and problem definition | 400 | ULB/Kaggle data: 284,807 transactions, 492 frauds (0.173%), PCA features V1–V28, Time, Amount, Class. Why accuracy is useless (99.8% by predicting "legit"). Limitation: two days only. Duplicates 0.38% (kept and reported). | `reports/validation/raw_validation.json`, `reports/ingestion_summary.json` |
| 3 | Original workflow | 450 | Why gpreda's notebook was chosen (2nd most-voted, Gold, typical experimental flow). Its steps and its weaknesses, with the replica numbers (0.853 → 0.910 → 0.971). | `notebooks/README.md`, `reports/baseline_replica.json`, `docs/figures/workflow_before.png` |
| 4 | New requirements and constraints | 350 | The 8 requirements and why the notebook cannot meet them. Use the README section 1 table. | README §1 |
| 5 | Reorganised MLOps workflow | 700 | Architecture diagram; each stage's role; tool-by-tool justification (why DVC rather than Airflow, MLflow registry aliases, Pandera, PSI vs KS, Evidently, Docker in CI). | `docs/figures/workflow_after.png`, README §2, `dvc.yaml` |
| 6 | Model development and experiment tracking | 650 | 3 model runs + 5 imbalance strategies (×3 seeds); time split; champion chosen by cost, not PR-AUC (explain why); imbalance choice justified with the comparison table. MLflow screenshots. No AutoML. | `reports/experiment_comparison.json`, `reports/imbalance_comparison.json`, `pr_curves_validation.png`, `imbalance_comparison.png`, MLflow screenshots |
| 7 | Systematic testing and validation | 650 | Pandera checks and the quarantined bad batch; 54 pytest tests (validation, ingestion, metrics, threshold, trigger, retraining, inference, evidence consistency); CI on 2 Python versions; threshold analysis (0.16 vs 0.5, cost curve). | `tests/`, `threshold_tradeoff_xgboost.png`, `confusion_val_xgboost.png`, CI screenshot |
| 8 | Monitoring, drift and retraining trigger | 900 | Batch simulation; drift reference choice (the 38–45% vs 10–14% finding); results table; trigger rule and justification; challenger and gate results; risks (see section 4 below). | `trigger_log.md`, `drift_calibration.json`, `monitoring_*.png`, `retraining_summary.json`, Evidently HTML |
| 9 | Reproducibility and deployment readiness | 400 | How someone reruns it (README quick start); DVC lock; run manifest (data hash, package versions, commit); Docker; CI on every push; weekly scheduled monitoring run; model card; what is still prototype-level (local MLflow, no serving API, labels assumed available). | README §3, §8, `reports/run_manifest.json`, `docs/MODEL_CARD.md`, Actions screenshots |
| 10 | Conclusion | 250 | What was reorganised, key lessons, future work. | – |
| – | AI use declaration | – | Separate section with sample prompts **and** outputs (required by the brief). | `docs/AI_USE_LOG.md` |

## 2. Figures (with suggested captions)

| File | Caption |
|---|---|
| `docs/figures/workflow_before.png` | Original notebook workflow (Preda, Kaggle) |
| `docs/figures/workflow_after.png` | Reorganised MLOps workflow for Nordlys Pay |
| `reports/figures/pr_curves_validation.png` | Precision–recall curves of the three tracked models on the validation slice |
| `reports/figures/imbalance_comparison.png` | Validation PR-AUC and cost of five imbalance-handling strategies (XGBoost, 3 seeds) |
| `reports/figures/threshold_tradeoff_xgboost.png` | Effect of the decision threshold on detection, false alarms and business cost (XGBoost, validation) |
| `reports/figures/confusion_val_xgboost.png` | Confusion matrix of the champion at the operating threshold 0.16 |
| `reports/figures/shap_summary.png` | SHAP summary of the champion model |
| `reports/figures/shap_local_top_alert.png` | Local explanation of the highest-scoring validation transaction |
| `reports/figures/monitoring_drift_share.png` | Share of drifted features per batch against the warning (30%) and retrain (50%) levels |
| `reports/figures/monitoring_psi_heatmap.png` | Feature PSI per batch relative to the validation reference |
| `reports/figures/monitoring_target_and_cost.png` | Target drift (fraud rate) and business-impact drift (cost per 1,000 transactions) per batch |
| `reports/figures/monitoring_performance.png` | PR-AUC, recall and precision per batch at the operating threshold |

## 3. Screenshots to take (MLflow UI and GitHub)

Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` after the pipeline, then capture:
1. **Experiments list** – `nordlys-fraud-detection` with the 3 training runs, the challenger runs and the monitoring run.
2. **Compare runs** – select the 3 training runs → *Compare* → parallel coordinates or metric table (val_op_total_cost, val_default_pr_auc).
3. **One run's page** – parameters, metrics and the artefacts tab (threshold figure, model folder).
4. **Model Registry** – `nordlys-fraud-detector` showing version 1 (champion) plus one version per challenger, and the `champion` / `challenger` aliases.
5. **After promotion** (`python -m src.promote --approve`) – aliases moved; `previous-champion` on v1.
6. **Evidently report** – open `reports/monitoring/evidently/scn_covariate_shift.html` in a browser.
7. **GitHub Actions** – a green CI run with the four jobs (two test jobs, pipeline, docker), and one
   *Scheduled monitoring* run page showing the status summary (trigger it with **Run workflow**).
8. **Terminal** – output of `dvc repro` / `dvc dag` and `python -m pytest`.

## 4. Discussion points the brief explicitly asks for (section 13)

| Risk named in the brief | What our evidence shows | How the design handles it |
|---|---|---|
| False drift alarms | Against day-1 training data, healthy windows show 38–45% drifted features. | Validation slice as reference; `hour` excluded; PSI (not KS) as the decision statistic; warning band before retrain. |
| Retraining on poor-quality data | `scn_bad_quality` was quarantined before scoring. | Validation runs on every batch; quarantined batches never reach retraining. |
| Delayed fraud labels | Labels assumed available here. | Rules work without labels (drift, prediction drift); performance rules report `LABELS_PENDING`; minimum of 10 labelled frauds. |
| Overreacting to short-term variation | prod_4 raised PERFORMANCE_ALERT (PR-AUC 0.634, 90% CI 0.46–0.79, 21 frauds), but its challenger was worse (0.496 vs 0.524) and was rejected. | Trigger → challenger → gate → human approval; no automatic swap. |
| Same data for model selection and threshold | Validation metrics may be slightly optimistic. | Production batches are never used for any choice, so they give the unbiased estimate; a separate calibration slice would leave ~50 frauds per decision (see model card §7). |
| Operational cost of frequent retraining | 3 alarms → only 1 challenger worth promoting. | Retraining is gated; the PR-AUC rule is 20% (not 10%) because per-batch PR-AUC is noisy. |
| Drift that does not hurt the model | `scn_covariate_shift`: 62% of features drifted, yet the champion kept PR-AUC 0.835 on the holdout. | The gate stops a pointless model swap; worth saying that drift ≠ degradation. |

## 5. Individual reflections (500–800 words each)

Each member writes their own. Suggested structure: contribution (be specific: which sections,
figures or tests) → what you learned about MLOps (e.g. why time splits matter, how drift
thresholds were calibrated) → challenges (e.g. noisy metrics with few frauds, choosing the
drift reference) → what you would do differently.

## 6. Things still to fill in

- [ ] Group member names and student IDs (README, report cover)
- [ ] Deadline and presentation date
- [ ] GitHub repository link (after the first push)
- [ ] Screenshots from section 3
- [ ] Each member's prompts in `docs/AI_USE_LOG.md`
