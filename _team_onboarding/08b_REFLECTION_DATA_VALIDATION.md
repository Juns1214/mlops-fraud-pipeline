# 8b. Individual reflection – Writer A: data, validation and baseline (500–800 words)

**Pipeline area:** data download, Pandera validation, time-based split, feature processing,
imbalance comparison, baseline replica of the original notebook, SHAP explainability.
**Report:** sections 1, 2, 3 and 6, and compiling the AI declaration. **Demo:** part 2 (3:15–6:15).

Write in the first person, in your own words, and describe only what you actually did.
Delete the italic prompts before submitting. The rubric rewards **specific contribution
evidence** and **genuine learning**: name files, figures, report sections and decisions.

**Name / student ID:** _
**Role in the group:** Data, validation and baseline

## 1. My contribution (≈ 200 words)
*What you did and where the evidence is: validation rules and quarantine
(`reports/validation/raw_validation.json`), the time split (Table 1), the baseline replica
(Table 2), the imbalance comparison (Table 6, Figure 4), SHAP (appendix Figure A1); report sections 1, 2, 3 and 6;
the AI declaration; demo part 2 (bad-batch quarantine, MLflow comparison, registry).*

## 2. What I learned about MLOps (≈ 250 words)
*Two or three ideas from your area, for example:*
- *auditing the notebook: its 0.853 ROC-AUC was computed from 0/1 labels (0.910 from probabilities),
  and a time split is the realistic test (ROC-AUC 0.970, PR-AUC 0.817);*
- *why validation must run before both training and scoring, and why a bad batch is quarantined;*
- *why resampling mostly moves the decision boundary, and why mild class weighting was kept.*

## 3. Challenges and how they were handled (≈ 200 words)
*For example: anonymised PCA features that cannot be explained in business terms, choosing
validation bounds that catch corruption without rejecting real outliers, noisy comparisons
with only 99 validation frauds.*

## 4. What I would do differently (≈ 100 words)
*For example: a longer dataset such as the Fraud Detection Handbook simulation, a separate
calibration slice, stricter validation rules learned from production data.*
