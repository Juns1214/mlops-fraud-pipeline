# 8c. Individual reflection – Writer B: monitoring, trigger and governance (500–800 words)

**Pipeline area:** drift scenarios, drift monitoring (PSI/KS, Evidently), retraining trigger,
challenger gate, promotion and rollback, scheduled monitoring workflow.
**Report:** sections 7, 8 and 10. **Demo:** part 3 (6:15–9:30).

Write in the first person, in your own words, and describe only what you actually did.
Delete the italic prompts before submitting. The rubric rewards **specific contribution
evidence** and **genuine learning**: name files, figures, report sections and decisions.

**Name / student ID:** _
**Role in the group:** Monitoring, trigger and governance

## 1. My contribution (≈ 200 words)
*What you did and where the evidence is: the drift scenarios (`data/scenarios`), the monitoring
results (`reports/monitoring/trigger_log.md`, Table 8, Figures 8–9), the trigger rules (Table 9),
the challenger gate (Table 10), promotion and rollback, the monitoring rules and alert decisions,
and the results of the scheduled monitoring run; report
sections 7, 8 and 10; demo part 3 (Evidently, `promote --approve`, GitHub Actions).*

## 2. What I learned about MLOps (≈ 250 words)
*Two or three ideas from your area, for example:*
- *why drift is measured against the validation slice (38–45% "drift" against day 1 vs 10–14%);*
- *why drift is not degradation: in the covariate-shift scenario 62% of features were flagged as
  drifted, yet on the challenger's holdout the champion and the challenger both scored PR-AUC 0.835,
  so there was no reason to replace the model;*
- *why concept drift needs labels: in the concept-drift scenario the feature-drift share stayed at
  10%, the same as normal batches, but once labels arrived recall fell to 0 and PR-AUC to 0.060;*
- *why the trigger starts a review with human approval instead of an automatic swap.*

## 3. Challenges and how they were handled (≈ 200 words)
*For example: noisy PR-AUC with only 20–45 frauds per batch (bootstrap intervals, minimum-label
rule), deciding the trigger levels, explaining delayed labels.*

## 4. What I would do differently (≈ 100 words)
*For example: delayed-label simulation, alerts sent to a real channel, a dataset long enough to
show seasonal drift.*
