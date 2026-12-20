# 8a. Individual reflection – Pipeline lead (Juns) (500–800 words)

**Role:** pipeline lead – designed and built the whole pipeline: data validation, time-based
split, training and experiment tracking, cost-based threshold, imbalance comparison, baseline
replica, drift monitoring, retraining trigger, challenger gate, promotion/rollback, DVC, CI/CD and
packaging. Led the design discussions with the two writers. Demo part 1 (0:00–3:15).

Write in the first person, in your own words. Delete the italic prompts before submitting.
The rubric rewards **specific contribution evidence** and **genuine learning**: name files,
commits, figures and decisions. Be honest about the role AI tools played (match the AI declaration).

**Name / student ID:** _
**Role in the group:** Pipeline lead (design and implementation of the MLOps pipeline)

## 1. My contribution (≈ 200 words)
*What you designed and built, and where the evidence is:*
- *the pipeline itself: `src/` modules and `dvc.yaml` (11 stages), all settings in `params.yaml`;*
- *the key design decisions you made and discussed with the team (decision log, file 3): time split,
  champion by business cost, mild class weighting, validation slice as drift reference, trigger
  levels, human-approved promotion;*
- *MLflow tracking and the Model Registry aliases; GitHub Actions CI and weekly scheduled
  monitoring; Dockerfile; 64 automated tests;*
- *the commit history on GitHub; handing results and evidence files to the writers; demo part 1.*

## 2. What I learned about MLOps (≈ 250 words)
*Pick two or three findings you made while building it, for example:*
- *auditing the original notebook: its 0.853 ROC-AUC was computed from 0/1 labels; scored from
  probabilities it was 0.910, so a pipeline must compute metrics the same way every time;*
- *drift needs the right reference: against day 1, healthy batches showed 38–45% "drift"; against
  the validation slice, 10–14% – which changed how the trigger levels were set;*
- *the business decision is not the model score: choosing the champion by cost and the threshold
  at 0.16, and checking that €1–€5 per alert does not move it (Bahnsen et al., 2013);*
- *drift is not degradation: the covariate-shift challenger was rejected because the champion
  was already robust, so the trigger starts a review, not an automatic swap.*

## 3. Challenges and how they were handled (≈ 200 words)
*Real problems you hit, for example:*
- *CI failures: the OpenML copy had no `Time` column (moved to the byte-identical Zenodo file,
  MD5-checked); SQLAlchemy/MLflow and Pandera version clashes; Windows wheels for Python 3.13;*
- *only 20–45 frauds per batch, so single-batch PR-AUC is noisy (bootstrap intervals, minimum-label rule);*
- *keeping the report, demo and code consistent while two teammates wrote from the results.*

## 4. What I would do differently (≈ 100 words)
*For example: a shared MLflow server instead of a local SQLite file, a separate calibration slice,
delayed-label simulation, a real serving API.*
