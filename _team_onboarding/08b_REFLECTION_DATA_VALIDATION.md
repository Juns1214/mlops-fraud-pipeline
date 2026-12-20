# 8b. Individual reflection – Data and validation (Writer A) (500–800 words)

**Role:** data-side review and reproduction – took part in the design discussions on data
validation and the time-based split, reproduced the pipeline on a second machine, verified the
data-quality, split and baseline-replica results, wrote report sections 1–5 and compiled the AI
declaration; demo part 2 (3:15–6:15).

Write in the first person, in your own words. Delete the italic prompts before submitting.
Every claim must be true: only describe what you actually did.

## Before you write: hands-on tasks (≈ 1–1.5 hours)
Do these on your own laptop so you have real experience to write about. Keep notes and
screenshots as you go.

1. **Run the project yourself** with `04_RUN_IT_YOURSELF.md`: `python -m pytest -q`
   (expect 64 passed), then `dvc repro`. Note anything that went wrong and how you fixed it.
2. **Check the data-quality evidence:** open `reports/validation/raw_validation.json` and
   `reports/ingestion_summary.json`, and confirm the numbers in report Table 1 match.
3. **See a bad batch get stopped:**
   `python -m src.inference --input data/scenarios/scn_bad_quality.parquet --output bad_scored.csv`
   and read why it is quarantined. Delete `bad_scored.csv` afterwards.
4. **Check the notebook's weakness:** compare the notebook's printed ROC-AUC (0.8529) with
   `reports/baseline_replica.json` (A 0.853 → B 0.910 → C 0.970).
5. **Compare runs in MLflow:** `mlflow ui --backend-store-uri sqlite:///mlflow.db`, open
   http://127.0.0.1:5000 and compare the three model runs.

**Name / student ID:** _
**Role in the group:** Data-side review and reproduction; report sections 1–5

## 1. My contribution (≈ 200 words)
*What you did, with evidence: the report sections you wrote (1–5, AI declaration), the tables
you built (Tables 1–4), reproducing the pipeline on your own laptop and checking the validation,
split and replica numbers against `reports/`, your input in the design discussions (e.g. which
validation rules matter), and your demo part (bad-batch quarantine, MLflow comparison, registry).*

## 2. What I learned about MLOps (≈ 250 words)
*Two or three ideas, explained through what you saw in tasks 1–5, for example:*
- *what it took to rerun the pipeline on a second machine, and which parts made it possible
  (pinned packages, DVC, the data checksum) – the reproducibility principle in practice;*
- *why data validation must run before both training and scoring, as you saw when the bad batch
  was quarantined instead of scored;*
- *what you learned from turning pipeline outputs into report evidence, e.g. why Tables 5 and 6
  differ (one seed vs three) and why consistency between code and report matters.*

## 3. Challenges and how they were handled (≈ 200 words)
*Real difficulties, for example: setting up the environment, understanding DVC and MLflow,
anonymised PCA features that cannot be explained in business terms, keeping report numbers
consistent with `reports/`.*

## 4. What I would do differently (≈ 100 words)
*For example: stricter validation rules learned from production data, a longer dataset, earlier
involvement in the code.*
