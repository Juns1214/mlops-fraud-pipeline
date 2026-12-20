# 8c. Individual reflection – Monitoring and governance (Writer B) (500–800 words)

**Role:** monitoring-side review and testing – took part in the design discussions on the
trigger rules and human approval, ran and tested the monitoring, trigger and promotion/rollback
steps, interpreted the monitoring results, wrote report sections 6–10; demo part 3 (6:15–9:30).

Write in the first person, in your own words. Delete the italic prompts before submitting.
Every claim must be true: only describe what you actually did.

## Before you write: hands-on tasks (≈ 1–1.5 hours)
Do these on your own laptop (and on GitHub) so you have real experience to write about. Keep
notes and screenshots as you go.

1. **Run the scheduled monitoring yourself:** GitHub → Actions → *Scheduled monitoring* →
   *Run workflow*. Read the summary on the run page (overall status, alerts, trigger table).
2. **Read the monitoring evidence:** `reports/monitoring/trigger_log.md` and the Evidently report
   `reports/monitoring/evidently/scn_covariate_shift.html`. Explain to yourself why prod_4 gives a
   PERFORMANCE_ALERT and why concept drift is invisible to the drift statistics.
3. **What-if on a trigger rule (do not commit):** in `params.yaml` change
   `drift_warning_share: 0.30` to `0.10`, run `python -m src.monitor`, and see how many natural
   batches now raise false warnings. Then undo everything with `git checkout -- params.yaml reports`.
4. **Promotion and rollback:** `python -m src.promote --approve --reason "test"` then
   `python -m src.promote --rollback --reason "test"`. Check the aliases in the MLflow UI and
   `reports/retraining/promotion_log.json`. Undo the log change with `git checkout -- reports`.
5. **Cost assumption:** read `reports/cost_sensitivity.md` and explain why the threshold stays at
   0.16 from €1 to €5 per alert.

**Name / student ID:** _
**Role in the group:** Monitoring-side review and testing; report sections 6–10

## 1. My contribution (≈ 200 words)
*What you did, with evidence: the report sections you wrote (6–10), the tables and figures you
interpreted (monitoring results, trigger rules, challenger gate, cost sensitivity), running the
scheduled monitoring workflow, your what-if test of the warning level and the promotion/rollback
test, your input in the design discussions (e.g. human approval before promotion), and your demo
part (Evidently, `promote --approve`, GitHub Actions).*

## 2. What I learned about MLOps (≈ 250 words)
*Two or three ideas, explained through what you saw in tasks 1–5, for example:*
- *what your 0.10 what-if showed: how a trigger level that is too sensitive floods the team
  with false alarms, and why the levels were set from the natural drift;*
- *what running promotion and rollback taught you about human-in-the-loop governance and why
  serving by registry alias makes rollback safe;*
- *what explaining the monitoring results in writing taught you, e.g. why concept drift is
  invisible to drift statistics but obvious from labels (scn_concept_drift).*

## 3. Challenges and how they were handled (≈ 200 words)
*Real difficulties, for example: noisy metrics with only 20–45 frauds per batch, deciding what
counts as drift, understanding PSI vs KS, explaining delayed labels.*

## 4. What I would do differently (≈ 100 words)
*For example: delayed-label simulation, a separate calibration slice, alert routing to a real
channel, a longer dataset with seasonal drift.*
