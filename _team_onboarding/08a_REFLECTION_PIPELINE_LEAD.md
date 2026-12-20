# 8a. Individual reflection – Pipeline lead (Juns) (500–800 words)

**Role:** pipeline lead – repository structure, DVC pipeline, MLflow tracking and registry,
CI/CD, packaging. Demo part 1 (0:00–3:15).

Write in the first person, in your own words. Delete the italic prompts before submitting.
The rubric rewards **specific contribution evidence** and **genuine learning**: name files,
commits, figures and decisions. Every claim must be true and checkable.

**Name / student ID:** _
**Role in the group:** Pipeline lead (code, orchestration, tracking, automation)

## 1. My contribution (≈ 200 words)
*What you built and where it is. Evidence you can point to:*
- *repository layout and `src/` modules; `dvc.yaml` (11 stages) and `params.yaml`;*
- *MLflow tracking and the Model Registry aliases (`champion`, `challenger`, `previous-champion`);*
- *GitHub Actions: CI on every push and the weekly scheduled monitoring run; the Dockerfile;*
- *the commit history on GitHub, and demo part 1;*
- *how you worked with the two writers: discussing design decisions together (decision log), handing over results for the report.*
*Be honest about the role AI tools played (match the AI declaration).*

## 2. What I learned about MLOps (≈ 250 words)
*Pick two or three and explain them through our project, for example:*
- *why reproducibility needs more than code: pinned packages, data hash, `dvc.lock`, run manifest;*
- *why the model is loaded from the registry by alias, so promotion needs no code change;*
- *why CI that reruns the full pipeline from scratch caught problems a local run did not.*

## 3. Challenges and how they were handled (≈ 200 words)
*Real problems you hit, for example: the OpenML copy of the data had no `Time` column, so CI
failed and the download moved to the byte-identical Zenodo copy; package incompatibilities
(SQLAlchemy and MLflow, Pandera versions, Windows wheels for Python 3.13); choosing the
champion by cost instead of PR-AUC.*

## 4. What I would do differently (≈ 100 words)
*For example: a shared MLflow server instead of a local SQLite file, a real serving API,
earlier CI from day one.*
