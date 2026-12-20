# 8a. Individual reflection – Juns: platform, tracking and integration (500–800 words)

**Pipeline area:** repository structure, DVC pipeline and `params.yaml`, model training with
MLflow tracking and the Model Registry, cost-based threshold and cost sensitivity, CI/CD with
GitHub Actions, Docker, run manifest; integrating and pushing the group's work.
**Report:** sections 4, 5 and 9. **Demo:** part 1 (0:00–3:15).

Write in the first person, in your own words, and describe only what you actually did.
Delete the italic prompts before submitting. The rubric rewards **specific contribution
evidence** and **genuine learning**: name files, figures, report sections and decisions.

**Name / student ID:** _
**Role in the group:** Platform, tracking and integration

## 1. My contribution (≈ 200 words)
*What you did and where the evidence is: `dvc.yaml` and the DVC stages, MLflow runs and registry
aliases, the threshold implementation and cost-sensitivity results, the CI workflow and the automation
that runs the scheduled monitoring job, the Dockerfile, the commit history; report sections 4, 5 and 9 (Tables 3–4, Figure 2); demo part 1.*

## 2. What I learned about MLOps (≈ 250 words)
*Two or three ideas from your area, for example:*
- *why reproducibility needs more than code: pinned packages, data checksum, `dvc.lock`, run manifest;*
- *why serving the model by registry alias means promotion and rollback need no code change;*
- *why the operating threshold is a business decision (0.16 by cost, unchanged from €1 to €5 per alert).*

## 3. Challenges and how they were handled (≈ 200 words)
*For example: CI failures (the OpenML copy had no `Time` column, so the download moved to the
MD5-checked Zenodo copy; SQLAlchemy/MLflow version clash); keeping everyone's work integrated
in one repository.*

## 4. What I would do differently (≈ 100 words)
*For example: a shared MLflow server instead of a local SQLite file, a real serving API.*
