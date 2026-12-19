# 8. Individual reflection – template (500–800 words)

Each member writes their own reflection. Delete the prompts in italics before submitting.
The rubric (10%, shared with the demo) rewards **specific contribution evidence** and
**genuine learning**, so name concrete files, figures, sections and decisions.

**Name / student ID:** _
**Role in the group:** _

## 1. My contribution (≈ 200 words)
*What did you personally do? Point to evidence: report sections you wrote, figures you made or
interpreted, commits under your GitHub account, parts of the demo you present.*

## 2. What I learned about MLOps (≈ 250 words)
*Pick two or three ideas and explain them in your own words, using our project. For example:*
- *why a time-based split gave different results from the notebook's random split (0.853 vs 0.970 ROC-AUC);*
- *why accuracy is meaningless at 0.17% fraud, and what PR-AUC and the cost-based threshold show instead;*
- *why drift was measured against the validation slice (38–45% "drift" vs 10–14% natural level);*
- *why the trigger starts a review rather than an automatic model swap (prod_4 and covariate-shift challengers were rejected).*

## 3. Challenges and how they were handled (≈ 200 words)
*Real difficulties, for example: coordinating remotely, understanding unfamiliar tools (DVC,
MLflow registry), noisy metrics with only 20–45 frauds per batch, deciding what counts as
"drift", keeping report numbers consistent with the code.*

## 4. What I would do differently (≈ 100 words)
*For example: a separate calibration slice, a longer dataset such as the Fraud Detection
Handbook simulation, delayed-label simulation, a shared MLflow server.*

## AI use (1–2 sentences)
*State briefly how you used AI and where your prompts are recorded (`docs/AI_USE_LOG.md`).*
