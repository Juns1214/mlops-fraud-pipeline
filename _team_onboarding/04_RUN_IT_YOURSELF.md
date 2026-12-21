# 4. Run it yourself (Windows)

> **Rule for the team:** run it on your laptop to learn and to practise the demo; **quote numbers
> only from `reports/` on GitHub.** Those are the official Linux results, reproduced on every push by
> GitHub Actions (directly and inside Docker). On Windows a few XGBoost figures come out slightly
> different (see Step 5), but every decision is the same.

About 30 minutes in total, most of it waiting. Running it once makes the reproducibility section
and the demo much easier to write and explain.

> **Do not commit or push anything from this run.** Running the pipeline changes files such as
> `dvc.lock`, `reports/run_manifest.json` and `reports/retraining/promotion_log.json` on your
> laptop. That is expected. Pipeline results are pushed only by Juns; you push only your own edits
> (for example your entries in `docs/AI_USE_LOG.md`), after a `git pull`.

## Before you start
- **Python 3.11 or 3.13** from https://www.python.org/downloads/ (tick *Add python.exe to PATH* during installation).
- **Git** from https://git-scm.com/download/win.
- **Access to the repository:** Juns adds you as a collaborator on GitHub; accept the email invitation.
- About 2 GB of free disk space.

## Step 1 – Download the repository
Open **PowerShell** and run:
```powershell
cd $HOME\Downloads
git clone https://github.com/Juns1214/mlops-fraud-pipeline.git
cd mlops-fraud-pipeline
```
A GitHub sign-in window may appear the first time. ✅ You should now see folders such as `src`, `tests` and `reports`.

## Step 2 – Create a virtual environment and install the packages
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
- If PowerShell says *running scripts is disabled*, run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, then activate again.
- The install takes 5–10 minutes.
- ✅ Your prompt now starts with `(.venv)`.

## Step 3 – Run the tests (1 minute)
```powershell
python -m pytest
```
✅ Expected: `64 passed` (plus a few warnings, which are fine – on Windows one of them says it
"could not find the number of physical cores"). These tests use small made-up data, so they work
before the real data is downloaded.

## Step 4 – Download the data (1–2 minutes)
```powershell
python -m src.fetch_data
```
✅ Expected last line: `creditcard.csv: 284,807 rows, 492 frauds -> OK`

## Step 5 – Run the whole pipeline (about 10–15 minutes)
```powershell
dvc repro --force
```
`--force` runs every stage from scratch, exactly as GitHub Actions does. Without it, DVC would
skip stages whose recorded inputs and outputs already match, and some lines below would not appear.
You will see each stage start (`Running stage 'validate'`, `'ingest'`, `'train'`, …). Lines to look for:
```
Raw data validation PASSED: 284,807 rows, 0 schema error group(s)
xgboost              val PR-AUC 0.8228  threshold 0.16  recall 0.879  precision 0.617
Champion: xgboost -> registered as version 1 (alias 'champion')
€5.00: threshold 0.16, alerts 141, total €5,478 (keep deployed: €5,478)
prod_4               PERFORMANCE_ALERT
scn_amount_shift     DRIFT_WARNING       (as expected)
scn_concept_drift    PERFORMANCE_ALERT   (as expected)
scn_covariate_shift  RETRAIN             (as expected)
scn_bad_quality      QUARANTINE          (as expected)
scn_concept_drift    v3  holdout PR-AUC champion 0.057 -> challenger 0.864  gate PASSED
Manifest: ... dependencies match pins: True
```
- `dvc dag` prints the pipeline as a diagram (useful for a slide).
- Running plain `dvc repro` afterwards prints *"Data and pipelines are up to date"*: nothing changed, so nothing reruns. That is DVC doing its job.
- **On Windows, some XGBoost numbers differ – this is expected.** You will see threshold **0.08**
  instead of 0.16, XGBoost PR-AUC 0.829 instead of 0.823, slightly different imbalance and
  challenger scores, and a different SHAP order. The Windows build of XGBoost rounds differently from
  the Linux build that produced the official results. Every *decision* is the same (champion, all
  nine monitoring statuses, which challengers pass), and logistic regression and random forest match
  exactly. Always quote the numbers in `reports/` (Linux), not your own run. For identical numbers,
  use Docker (README, "Reproducing the exact numbers").
  *Why:* we ruled out the data (Linux reproduces 0.823 on the files a Windows run created), the seeds
  (logistic regression and random forest match exactly), the CPU thread count (4 and 12 threads give
  the same Linux result) and package versions (all match the pins). What remains is XGBoost's
  compiled code: the Windows and Linux builds use different compilers, which round floating-point
  arithmetic slightly differently. When two candidate splits score almost the same, that tiny
  difference can pick a different split, and later trees follow from it.
- Version numbers (v1, v3, …) assume this is your first full run. Every extra `--force` run registers
  new versions, so the numbers go up.
- No DVC? `python run_pipeline.py` runs the same stages.

## Step 6 – Look at the experiments in MLflow (screenshots)
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000 in your browser. Then:
1. **Experiments → `nordlys-fraud-detection`:** three training runs (`logistic_regression`, `random_forest`, `xgboost`), three `challenger_*` runs and a `monitoring_v1` run.
2. Tick the three training runs → **Compare**: look at `val_op_total_cost` and `val_default_pr_auc`.
3. Click the `xgboost` run: **Parameters**, **Metrics** and **Artifacts** (threshold figure, confusion matrix, `model` folder).
4. **Models → `nordlys-fraud-detector`:** versions 1–4; aliases `champion` (v1) and `challenger` (v3)
   after a first full run.
5. Also look at the experiments `imbalance-handling` and `baseline-notebook-replica`.

Stop MLflow with `Ctrl + C` when finished.

## Step 7 – Look at the drift report
Open `reports\monitoring\evidently\scn_covariate_shift.html` in your browser (double-click it).
It shows, feature by feature, which distributions shifted in the covariate-shift scenario.

## Step 8 – See validation block a bad batch
```powershell
python -m src.inference --input data/scenarios/scn_bad_quality.parquet --output bad.csv
```
✅ Expected: `Batch REJECTED by data validation: ...` listing the Amount, V10 and V5 problems.

Score a good batch for comparison:
```powershell
python -m src.inference --input data/batches/prod_1.parquet --output scored.csv
```
✅ Expected: `Scored 24,920 rows with v1 @ 0.16: 51 sent for review`

## Step 9 – Promote and roll back (the human-approval step)
```powershell
python -m src.promote             # shows the pending request, changes nothing
python -m src.promote --approve   # v3 becomes champion; v1 becomes previous-champion
python -m src.promote --rollback  # back to v1
```
Refresh the MLflow **Models** page after each command to see the aliases move.

## Step 10 – See CI and scheduled monitoring on GitHub
Repository → **Actions**:
- **CI:** one run per push, with four green jobs (tests on Python 3.11, tests on Python 3.13, full pipeline rerun, Docker).
- **Scheduled monitoring:** click **Run workflow** → wait about 10 minutes → open the run → **Summary** shows the overall status, alerts and the trigger table.

## If something goes wrong
| Problem | Fix |
|---|---|
| `python` not found | Reinstall Python and tick *Add python.exe to PATH* |
| `dvc` not found | The virtual environment is not active: run `.venv\Scripts\Activate.ps1` |
| Download fails in step 4 | Download `creditcard.csv` from Kaggle and put it in `data\raw\` |
| MLflow page empty | Run `mlflow ui` from inside the `mlops-fraud-pipeline` folder |
| Numbers differ slightly | Only training times, the git commit in the run manifest and (after repeated runs) model version numbers should differ; anything else, tell Juns |
| `git status` shows changed files | Expected after running the pipeline; do not commit them. To reset: `git restore .` |
