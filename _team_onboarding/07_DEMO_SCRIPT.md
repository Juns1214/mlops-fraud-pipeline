# 7. Demo script (8–10 minutes)

**Speakers:** A = report writer A, B = report writer B, C = Juns (code). Swap freely, but every member must be able to answer questions on any part (see files 2 and 3).

**Before the demo:** run `dvc repro` once (about 10 minutes), keep `mlflow ui` open in a browser
tab, and keep the Evidently HTML and the GitHub Actions page open in other tabs.
Do **not** run training live; show its results instead.

| Time | Speaker | Show | Say (key points) |
|---|---|---|---|
| 0:00–1:00 | A | Title slide, `workflow_before.png` | Nordlys Pay wants to put a notebook fraud model into operation. The notebook: random split, ROC-AUC only, raw `Time`, nothing saved or monitored. |
| 1:00–2:00 | A | `reports/baseline_replica.json` | Our replica reproduces the notebook's 0.853 exactly; it rises to 0.910 once scored from probabilities, so the original evaluation was wrong, not just incomplete. |
| 2:00–3:00 | B | `workflow_after.png`, `dvc dag` in terminal | The 8 requirements map to pipeline stages; one command (`dvc repro`) reruns it; `params.yaml` holds every setting. |
| 3:00–4:30 | B | MLflow UI: compare runs, `imbalance-handling` experiment, Model Registry | 3 tracked runs; champion chosen by business cost; imbalance strategies compared and mild class weighting justified; registered as v1 with alias `champion`; threshold 0.16 instead of 0.5, and why. |
| 4:30–5:30 | C | Terminal: `python -m src.inference --input data/scenarios/scn_bad_quality.parquet --output x.csv` | Data validation rejects a corrupted batch before scoring (Pandera). |
| 5:30–7:30 | C | `trigger_log.md`, `monitoring_drift_share.png`, Evidently HTML | Five scenarios produce exactly the expected decisions. Drift reference choice (38–45% vs 10–14%). prod_4 is a real alarm with a wide confidence interval. |
| 7:30–9:00 | A | `retraining_summary.json`, then `python -m src.promote --approve`, then refresh the MLflow registry | Only the concept-drift challenger passed the gate; a person approves; aliases move; `--rollback` exists. |
| 9:00–10:00 | B | GitHub Actions: green CI run + a *Scheduled monitoring* run page, limitations slide | CI reruns everything on every push; a weekly scheduled run publishes the monitoring decision; limitations: two days of data, synthetic scenarios, shared validation slice, label delay, local MLflow. |

**Backup if something fails live:** screenshots of every step in the slides.
