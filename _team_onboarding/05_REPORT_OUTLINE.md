# 5. Report outline

Technical report, **4,000–5,000 words**, structure from brief section 15, **APA 7** referencing.
For each section below: who writes it, word budget, what to say, the evidence (file in the
repository), figures and tables to include, which references to cite (keys from file 6),
and one or two **example sentences** to show the register. **Rewrite the examples in your own
words**: they show the point and the tone, not text to paste.

Style: formal academic register, British spelling, "percent" as one word, hedged where a claim
goes beyond our evidence (*may*, *could*, *suggests*), short sentences, explicit connectives
(*However*, *Therefore*). Refer to the work consistently as "this report". Explain why each
piece of evidence matters rather than only listing numbers.

Link: https://docs.google.com/document/d/17DSOctbG4m5N_JuAdBNBxG0I73gpsq6UiQ-Baj5tnEk/edit?usp=sharing
---

## 5.0 Split between the two writers

| Writer | Sections | Words | Also responsible for |
|---|---|---:|---|
| **A** | 1 Introduction · 2 Dataset · 3 Original workflow · 4 Requirements · 5 Reorganised workflow | ~2,250 | Compiling the AI declaration; formatting the reference list; Figures 1–2 |
| **B** | 6 Model development · 7 Testing and validation · 8 Monitoring and retraining · 9 Reproducibility · 10 Conclusion | ~2,550 | Numbering figures and tables; screenshots (with Juns) |

Why this split: A covers the "why" and the architecture (rubric: workflow reorganisation 20%,
tools 20%); B covers the "how" and the evidence (testing/monitoring 20%, implementation 15%,
reproducibility 15%). Section 8 is the longest and most technical, so B has slightly fewer other
duties. **Juns checks every number against `reports/` before submission.**

Total ≈ 4,800 words, leaving room under the 5,000 limit. Each section below starts with
**Read first**: the files to read before writing it, so you can write without asking Juns.

## 5.0b Suggested figures and tables (keep numbering consistent)

| ID | Content | File | Section | Priority |
|---|---|---|---|---|
| Fig. 1 | Original notebook workflow | `docs/figures/workflow_before.png` | 3 | essential |
| Fig. 2 | Reorganised MLOps workflow | `docs/figures/workflow_after.png` | 5 | essential |
| Fig. 3 | PR curves of the three models | `reports/figures/pr_curves_validation.png` | 6 | essential |
| Fig. 4 | Imbalance strategies | `reports/figures/imbalance_comparison.png` | 6 | essential |
| Fig. 5 | MLflow Model Registry with aliases (screenshot) | take from MLflow UI | 6 | essential |
| Fig. 6 | Threshold trade-off and cost (XGBoost) | `reports/figures/threshold_tradeoff_xgboost.png` | 7 | essential |
| Fig. 7 | Threshold and cost at €1 / €2.50 / €5 per alert | `reports/figures/cost_sensitivity.png` (or the table in `reports/training/cost_sensitivity.md`) | 7 | recommended |
| Fig. 8 | Drift share per batch with warning/retrain lines | `reports/figures/monitoring_drift_share.png` | 8 | essential |
| Fig. 9 | Target and cost drift per batch | `reports/figures/monitoring_target_and_cost.png` | 8 | recommended |
| Fig. 10 | GitHub Actions: green CI run or scheduled-monitoring summary (screenshot) | GitHub | 9 | recommended |
| Fig. A1 | SHAP summary | `reports/figures/shap_summary.png` | appendix (mentioned in 6) | optional |
| Table 1 | Time-based split | `reports/data/ingestion_summary.json` | 2 | essential |
| Table 2 | Baseline replica A/B/C | `reports/training/baseline_replica.json` | 3 | essential |
| Table 3 | Requirement → stage → tool → evidence | build from README §1 | 4 | essential |
| Table 4 | MLOps principles (Kreuzberger et al.) → our implementation | 5.5 below | 5 | essential |
| Table 5 | Model comparison | `reports/training/experiment_comparison.json` | 6 | essential |
| Table 6 | Imbalance comparison | `reports/training/imbalance_comparison.json` | 6 | essential |
| Table 7 | Validation checks and results | file 2, stage 2 | 7 | essential |
| Table 8 | Monitoring results per batch | `reports/monitoring/trigger_log.md` | 8 | essential |
| Table 9 | Trigger rules and justification | file 2, stage 12 | 8 | essential |
| Table 10 | Challenger and gate results | `reports/retraining/retraining_summary.json` | 8 | essential |

Numbers follow the order in which each figure and table is first mentioned in the text. If one is
dropped or moved to an appendix, renumber the rest so there are no gaps (appendix items: A1, A2, …).
If space is tight, move Fig. 9 and Table 7 to the appendix as well.

---

## Title page
Title (suggestion): *Reorganising a Notebook-Based Credit Card Fraud Detection Workflow into a
Reproducible MLOps Pipeline*. Module MAI5023 MLOps; group members and IDs; GitHub link
(https://github.com/Juns1214/mlops-fraud-pipeline); word count; date.

---

## 1 Introduction (Writer A, ~350 words)
**Read first:** file 1 (sections 1.1–1.3); brief sections 1–3 (scenario and learning objective).
**Points**
- Context: fraud models often work in notebooks but fail in operation; most of a production ML system is not the model code (Sculley et al., 2015, Fig. 1).
- Scenario: Nordlys Pay, a fictional European payment provider, wants to operationalise an experimental notebook model.
- Learning objective: "reorganise workflows by employing MLOps tools to address new requirements or constraints".
- Define MLOps briefly (Kreuzberger et al., 2023).
- Aim of this report and a one-line roadmap of the sections.
- State early that the focus is the workflow, not maximum accuracy, and that no AutoML was used.

**Cite:** Sculley et al. (2015) [E4]; Kreuzberger et al. (2023) [E1]; Paleyes et al. (2022) [E24] – a recent survey showing deployment problems arise at every stage, which is why the project reorganises the whole workflow rather than only the model.

**Example sentences**
> Machine learning models that perform well in an experimental notebook do not necessarily perform reliably in operation, because the surrounding data, monitoring and deployment processes often account for most of the system (Sculley et al., 2015).

> This report therefore evaluates how far a widely used Kaggle notebook can be reorganised into a reproducible workflow that addresses eight operational requirements, rather than seeking the highest possible accuracy.

---

## 2 Dataset and problem definition (Writer A, ~400 words)
**Read first:** file 2, stages 1–3; decisions D3 and D13; `reports/data/`.
**Points**
- ULB / Worldline dataset: 284,807 European card transactions over two days in September 2013; 492 frauds (0.172%); V1–V28 are PCA components; `Time`, `Amount`, `Class` interpretable.
- Why accuracy is meaningless: predicting "legitimate" for every transaction is about 99.8% accurate but catches no fraud. The dataset's own curators recommend AUPRC.
- Problem framing: binary classification of each transaction; a score is turned into an analyst review decision.
- Validation results on the raw file (all checks passed; 0.38% duplicates kept and reported).
- **Table 1** (time-based split) and why it is time-based (detail in Section 7/8).
- Limitations: two days only; anonymised features; 2013 data; synthetic scenarios needed for long-term drift.

**Evidence:** `reports/data/raw_validation.json`, `reports/data/ingestion_summary.json`.
**Cite:** Dal Pozzolo et al. (2015) [E14b] – the paper that released the dataset; Machine Learning Group – ULB (n.d.) [E12]; Le Borgne et al. (2022) [E11] for the temporal nature of transactions.

**Example sentences**
> The dataset contains 284,807 card transactions recorded over two days in September 2013, of which only 492 (0.172 percent) are fraudulent (Dal Pozzolo et al., 2015).

> A classifier that labelled every transaction as legitimate would therefore exceed 99.8 percent accuracy while detecting no fraud, which is why accuracy is not reported in this project.

---

## 3 Original workflow (Writer A, ~450 words)
**Read first:** `notebooks/README.md` (weakness table); file 2, stage 8; decisions D1 and D2; `docs/figures/workflow_before.png`.
**Points**
- Why Preda's notebook (D1): second most-voted notebook on the dataset, Gold medal, clear linear flow, weaknesses that map onto the requirements. Credit it properly.
- **Figure 1** and a short description of its steps (load → EDA → shuffled 64/16/20 split → five models → ROC-AUC printed).
- What it does well: thorough EDA, several model families, identifies XGBoost/LightGBM as strong.
- Weaknesses, each tied to a requirement: no validation (R6), random split (R1/R2), raw `Time`, ROC-AUC only and from hard labels (R3), fixed 0.5 (R4), nothing tracked or saved (R7), no environment pinning (R5), no monitoring or retraining (R2/R8).
- **Table 2** (replica): ROC-AUC 0.853 as written → 0.910 from probabilities → 0.970 (PR-AUC 0.817) with our time split and features; the last step reflects several changes, not the split alone. Explain that A reproduces the published value exactly, so the replica is faithful.

**Evidence:** `notebooks/README.md`, `reports/training/baseline_replica.json`.
**Cite:** Preda (2021) [E23]; Saito and Rehmsmeier (2015) [E9] for why ROC alone can mislead.

**Example sentences**
> Re-running the notebook's random forest reproduced its published ROC-AUC of 0.853 exactly; however, the same model scored 0.910 when the metric was computed from predicted probabilities, which indicates that the original evaluation understated the model rather than merely omitting other metrics.

> The shuffled split also allowed the model to learn from transactions that occurred after those it was evaluated on, which could not happen in operation.

---

## 4 New requirements and constraints (Writer A, ~350 words)
**Read first:** brief section 4 (R1–R8); README section 1 (requirement → stage table); the **Requirement** line under each stage in file 2.
**Points**
- The eight requirements (R1–R8) and why the notebook cannot meet each one.
- **Table 3**: requirement → pipeline stage → tool → evidence file (start from README §1 and add the evidence column).
- Constraints: two-day dataset, CPU-only laptop, no AutoML, no paid cloud, group of three.

**Cite:** none needed beyond the brief; optionally Breck et al. (2017) [E7/E8] for production-readiness tests.

**Example sentence**
> Table 3 maps each requirement to the stage that addresses it and to the file that evidences it, so that every claim in the following sections can be traced to an output of the pipeline.

---

## 5 Reorganised MLOps workflow (Writer A, ~700 words)
**Read first:** file 2 from start to end (stage order); decision D16 (tool choices) plus D7 and D11; README sections 2–4; `docs/figures/workflow_after.png`.
**Points**
- **Figure 2** and a walk through the stages (file 2 order). Emphasise the two paths: training (validate → ingest → train → threshold → register) and production (batch → validate → score → monitor → trigger → challenger → gate → human approval).
- **Table 4 – principles of Kreuzberger et al. (2023) mapped to our implementation:**

  | Principle (Kreuzberger et al., 2023) | Our implementation |
  |---|---|
  | P1 CI/CD automation | GitHub Actions: tests on 2 Python versions, full rerun, Docker build on every push |
  | P2 Workflow orchestration | DVC pipeline (`dvc.yaml`, 11 stages) |
  | P3 Reproducibility | fixed seeds, pinned packages, run manifest; clean rerun gave identical results |
  | P4 Versioning | Git (code), `dvc.lock` (data/output hashes), MLflow Model Registry (models) |
  | P5 Collaboration | shared GitHub repository, documented stages |
  | P6 Continuous training and evaluation | challenger retraining with a promotion gate |
  | P7 ML metadata tracking | MLflow runs: parameters, metrics, artefacts, git commit, data hash |
  | P8 Continuous monitoring | monitoring stage + weekly scheduled GitHub Actions run |
  | P9 Feedback loops | trigger → challenger → gate → human approval → promotion or rollback |

- Tool-by-tool justification (D16): what each tool does in *our* workflow and why it was chosen over the alternative, including why DVC rather than the brief's orchestration examples (Prefect, Airflow, Kubeflow). Keep it about our use, not a product description; the rubric rewards explaining *why* each tool was selected.
- For each stage in Figure 2, say in one line how it contributes to operational readiness (the brief asks for this explicitly).
- Two design decisions that show judgement: champion by business cost (D7) and the drift reference (D11) – introduce briefly here, detail in 6 and 8.

**Cite:** Kreuzberger et al. (2023) [E1–E3]; Zaharia et al. (2018) [E17]; Bantilan (2020) [E18]; Breck et al. (2017) [E7].

**Example sentences**
> Kreuzberger et al. (2023) identify nine principles of MLOps, including workflow orchestration, versioning, continuous monitoring and feedback loops; Table 2 shows how each principle was implemented in the reorganised workflow.

> DVC was selected for orchestration because it reruns only the stages whose code, data or parameters have changed and records their hashes in a lock file, without requiring a separate scheduling server.

---

## 6 Model development and experiment tracking (Writer B, ~550 words)
**Read first:** file 2, stages 5, 7 and 9; decisions D6, D7 and D10; the MLflow UI (file 4, step 6).
**Points**
- Three models (D6), all hyperparameters fixed in `params.yaml`; no AutoML. This exceeds the brief's minimum of a baseline plus at least two experiment runs: 3 model runs, 15 imbalance runs (5 strategies × 3 seeds), the notebook replica runs and the challenger runs, all in MLflow.
- **Table 5** and **Figure 3**. Champion chosen by cost, not PR-AUC (D7), and why: PR-AUC differences of about 0.01 with 99 frauds are within noise.
- **Imbalance handling, Table 6 and Figure 4 (D10):** five strategies, three seeds; mild weighting chosen; resampling mainly shifts the decision boundary.
- **Keep Tables 5 and 6 consistent:** both use the same setting, mild class weighting (`scale_pos_weight = 10` in `params.yaml`). Table 5 shows the single registered champion run (seed 42): PR-AUC 0.823, threshold 0.16, cost €5,478 (`reports/training/champion.json`). Table 6 shows the mean ± SD over seeds 42, 7 and 2024, with the threshold re-chosen for each seed: PR-AUC 0.830 ± 0.006, cost €5,453 ± 32 (`reports/training/imbalance_comparison.json`). The difference is seed variation, not a different model; add a table note saying so.
  > The registered champion is the seed-42 run of the mild-weighting configuration; Table 6 reports the same configuration averaged over three seeds, which explains the small difference from Table 5. This directly answers the lecturer's request to report and justify the balancing method.
- MLflow: what each run records (parameters, metrics, figures, model, git commit, data hash); Model Registry versions and aliases; **Figure 5** screenshot.
- SHAP: top features, audit value, limitation of anonymised features (appendix Figure A1, optional).

**Evidence:** `reports/training/experiment_comparison.json`, `reports/training/imbalance_comparison.json`, `reports/training/champion.json`, `reports/training/explainability.json`, MLflow UI.
**Cite:** Chen and Guestrin (2016) [E21]; Chawla et al. (2002) [E22]; Elkan (2001) [E13]; Dal Pozzolo et al. (2015) [E14] – undersampling keeps the ranking but shifts probabilities, so the threshold must be adjusted, which matches our result; Zaharia et al. (2018) [E17]; Lundberg and Lee (2017) [E20].

**Example sentences**
> Logistic regression achieved the highest validation PR-AUC (0.833); however, the difference from XGBoost (0.823) is small relative to the uncertainty expected from only 99 validation frauds, and XGBoost produced the lowest business cost at its operating threshold (€5,478). XGBoost was therefore registered as the champion.

> Elkan (2001) argues that changing the class balance of the training data has little effect on standard decision-tree and Bayesian learners, and recommends learning from the data as given and then making cost-based decisions. The results are consistent with this view: undersampling raised recall at the default threshold to 0.88 but reduced precision to 0.42, which suggests that it mainly shifted the decision boundary.

---

## 7 Systematic testing and validation (Writer B, ~550 words)
**Read first:** file 2, stages 2, 6 and 6b; decisions D5, D8, D9 and D17; the `tests/` folder and the Pytest row in README section 2.
**Points**
- Data validation (**Table 7**): the five checks the brief lists – schema, data types, missing values, value ranges and target distribution (fraud rate) – plus duplicates and row count; results on raw data, the quarantined bad batch; why bounds are wide (D5).
- Automated tests: 64 pytest tests covering validation, split, metrics, threshold, imbalance, training reproducibility, inference, drift, trigger, retraining, manifest and evidence consistency; run on Python 3.11 and 3.13 on every push.
- Model performance tests (named in the brief): each model must learn a known signal in the unit tests; the challenger gate is a performance test against the champion before promotion; CI checks that a full rerun reproduces the committed results.
- Metrics suitable for imbalance: PR-AUC, recall, precision, F1, FPR, FNR, confusion matrix, cost; why PR-AUC over ROC-AUC.
- **Threshold analysis, Figure 6 (D8, D9):** cost model, recall floor, 0.16 vs 0.5 (recall 0.879 vs 0.838; cost €5,478 vs €5,947); sensitivity to a single high-value fraud.
- **Cost-assumption check, Figure 7 (D8):** the cost rule follows Bahnsen et al. (2013); €5 is the upper end of the €1–€5 range they tested. Result: the threshold stays at 0.16 at all three values (recall 0.879, 141 alerts); total cost €4,914 / €5,125 / €5,478.
  > Because the €5 review cost is an assumption, the threshold was re-selected at €1.00, €2.50 and €5.00 per alert, the range tested by Bahnsen et al. (2013). The selected threshold remained 0.16 in every case, with recall 0.879 and 141 alerts; only the estimated total cost changed, from €4,914 to €5,478. This suggests that the operating decision is robust to the assumed review cost within this range, because missed fraud (€4,773) dominates the total. However, the absolute cost figures should be read as illustrative, since a real organisation would substitute its own review cost.
- Validation slice used for both selection and threshold: stated limitation (D17).

**Evidence:** `tests/`, `reports/data/raw_validation.json`, `reports/training/thresholds/threshold_table_xgboost.csv`, Figure 6.
**Cite:** Breck et al. (2017) [E7, E8]; Saito and Rehmsmeier (2015) [E9]; Le Borgne et al. (2022) [E10]; Elkan (2001) [E13]; Bahnsen et al. (2013) [E26] – same cost matrix, €2.50 main value, €1–€5 tested.

**Example sentences**
> Following Breck et al. (2017), expectations about the data were encoded as a schema that is checked automatically, both on the raw file and on every incoming batch.

> Lowering the threshold from 0.5 to 0.16 increased validation recall from 0.838 to 0.879 at the cost of 29 additional alerts, and reduced the estimated total cost from €5,947 to €5,478.

---

## 8 Monitoring, drift analysis and retraining trigger (Writer B, ~900 words) – the most important section
**Read first:** file 2, stages 10–14; decisions D11, D12, D14, D18 and D19; README sections 7 (trigger rule) and 8 (limitations); `reports/monitoring/trigger_log.md`.
**Points**
1. **Batch simulation:** four natural batches + five labelled scenarios (D12), and why the brief's simulated dataset was not used (D13).
   **Describe the natural batches precisely:** prod_1–prod_4 are not used to train the champion, choose it or set its threshold, so they give an out-of-time test of the fixed model. They are not fully independent of the whole system, though: their natural drift level (10–14%) was used to set the drift trigger levels (D18), and labelled batches are later reused as extra training data for challengers. So write that they test the model out of time, not that they independently validate the monitoring thresholds.
   > The four production batches were not used for model training, champion selection or threshold selection, so they provide an out-of-time evaluation of the deployed model. However, their natural drift levels informed the drift-trigger thresholds, so they do not constitute an independent test of the monitoring rules themselves.
2. **What is monitored:** feature, key-feature, prediction, target, performance and business-cost drift; PSI as the decision statistic, KS for reference (D11).
3. **Drift reference finding (D11):** 38–45% vs 10–14%; why the validation slice is the reference; `hour` excluded. A strong point for "thoughtful engineering decisions".
4. **Results – Table 8, Figures 8 and 9:** map the scenarios to the brief's expected-behaviour table (section 13): normal batch → no trigger (`scn_normal` OK); shifted Amount → drift warning (`scn_amount_shift`); lower recall → performance trigger (`scn_concept_drift`); many shifted features → retraining trigger (`scn_covariate_shift`); plus a bad-quality batch → quarantine. All five scenarios gave the expected decision; prod_4 is a real alert with a wide interval; concept drift is invisible to drift statistics but obvious from labels; amount shift nearly triples cost per 1,000 transactions.
5. **Trigger rule – Table 9 (D18)** and its justification, including why the PR-AUC rule is a 20% drop rather than the brief's 10% example (single-batch PR-AUC is noisy with 20–45 frauds, e.g. prod_4's 90% interval 0.46–0.79), while the 30% drift share follows the brief's example.
6. **What happens next – Table 10 (D14):** challenger, gate, human approval, rollback; two of three challengers rejected.
7. **Risks the brief asks about** (map each to evidence):

| Risk (brief section 13) | Our evidence | How the design handles it |
|---|---|---|
| False drift alarms | 38–45% "drift" against day-1 data | validation-slice reference, PSI not KS, warning band below retrain |
| Retraining on poor-quality data | `scn_bad_quality` quarantined | validation before scoring; quarantined batches never reach retraining |
| Delayed fraud labels | labels assumed available here | drift and prediction drift need no labels; `LABELS_PENDING`; minimum 10 frauds |
| Overreacting to short-term variation | prod_4 alert, PR-AUC 0.634 (CI 0.46–0.79), challenger worse | 20% rule, confidence intervals, gate + human approval |
| Operational cost of frequent retraining | 3 alarms → 1 useful challenger | gated retraining, no automatic swap |
| Drift that does not hurt the model | covariate shift: 62% of features drifted, yet on the challenger holdout champion and challenger both scored PR-AUC 0.835 | the gate prevents a pointless model swap |

8. **Limitations (the brief requires this):** two days of data and replayed batches are not the same as long-term production monitoring in a real bank; scenarios are synthetic; labels are assumed to arrive with the batch.

**Evidence:** `reports/monitoring/trigger_log.md`, `drift_calibration.json`, `monitoring_summary.json`, `reports/retraining/retraining_summary.json`, `reports/monitoring/evidently/scn_covariate_shift.html`.
**Cite:** Gama et al. (2014) [E15]; Yurdakul (2018) [E16]; Kreuzberger et al. (2023) [E3]; Sculley et al. (2015) [E5]; Breck et al. (2017) [E8]; Le Borgne et al. (2022) [E11]. Shankar et al. (2024) [E25] – practitioners face delayed labels and alert fatigue, which supports the minimum-label rule and the separate warning tier; Paleyes et al. (2022) [E24] – production monitoring is still an open problem.

**Example sentences**
> Gama et al. (2014) distinguish real concept drift, a change in the relationship between inputs and the target, from virtual drift, a change in the input distribution alone. The concept-drift scenario illustrates why this distinction matters: only 10 percent of features drifted, yet recall fell to zero.

> When batches were compared with the training day, between 38 and 45 percent of features exceeded the PSI threshold even in healthy windows, because the PCA components follow time-of-day patterns. Therefore, the validation slice was adopted as the reference, which reduced the natural level to between 10 and 14 percent.

> The trigger was designed to initiate a review rather than an automatic replacement. This design appears justified by the results: of three challengers, only the one trained after genuine concept drift outperformed the champion.

---

## 9 Reproducibility and deployment readiness (Writer B, ~350 words)
**Read first:** README section 3 (Quick start, including "Reproducing the exact numbers") and section 8 (limitations); file 4; file 2, stage 15 and "Reproducibility and automation layer"; decisions D15, D16 and D21; `docs/MODEL_CARD.md`.
**Points**
- How another person reruns it (README quick start; file 4 of this folder).
- Evidence that it works elsewhere: GitHub Actions rebuilt everything from scratch on another machine and reproduced every number (only training times differed), both directly and inside the Docker image; **Figure 10**.
- **Cross-platform finding (worth a short paragraph):** a native Windows run gave the same decisions (champion, all nine trigger outcomes, gate results) but slightly different XGBoost figures (threshold 0.08 vs 0.16, PR-AUC 0.829 vs 0.823), even with identical seeds, data and package versions; logistic regression and random forest were identical. Ruled out: the data (Linux reproduces the official result on the Windows-generated split), the seeds (the other two models match exactly), CPU thread count (4 and 12 threads give the same Linux result) and package versions (the run manifest shows all match the pins). The likely cause is the compiled XGBoost library: the Windows and Linux builds use different compilers, which round floating-point arithmetic slightly differently, so near-tied split candidates can be resolved differently. Pinned versions are therefore necessary but not sufficient: the platform is part of the environment, which is why the Docker image (a fixed Linux runtime) and the Linux CI run define the official numbers.
  > Even with identical seeds, data and package versions, a native Windows run produced slightly different XGBoost results, with an operating threshold of 0.08 rather than 0.16. However, every operational decision was unchanged. This suggests that pinning library versions may not be sufficient for bit-identical reproducibility, so the official results were defined by a containerised Linux runtime that any reviewer can rerun.
- Run manifest, `dvc.lock`, pinned packages, Docker image built in CI, weekly scheduled monitoring run.
- Model card: intended use and out-of-scope use (no automatic blocking; batch only).
- Prototype limitations: local MLflow (SQLite), no serving API, labels assumed available, two-day data, synthetic scenarios, shared validation slice.

**Evidence:** `reports/run_manifest.json`, `.github/workflows/`, `Dockerfile`, `docs/MODEL_CARD.md`.
**Cite:** Kreuzberger et al. (2023) [E2]; Breck et al. (2017) [E8]; Mitchell et al. (2019) [E19]. Shankar et al. (2024) [E25] – engineers manually supervise promotion and keep fallback versions, matching `promote --approve` and the `previous-champion` alias.

**Example sentence**
> A complete rerun on a separate GitHub Actions machine, starting from an empty environment, reproduced every reported metric; only training durations differed, which suggests that the workflow meets the requirement that another team member can reproduce it from the repository instructions.

---

## 10 Conclusion (Writer B, ~200 words)
**Read first:** the ★ decisions in file 3; your own sections 6–9 and Writer A's section 5 (no new material here).
- What was reorganised and the three most important lessons: (1) the original evaluation contained a calculation error and was not realistic for deployment; (2) drift statistics alone mislead without the right reference and label-based monitoring; (3) a trigger should start a gated review, not an automatic swap.
- Future work: longer data (the Handbook simulator), delayed-label simulation, a separate calibration slice, a shared MLflow server, a serving API, fairness checks if customer attributes become available.
- No new results or citations in the conclusion.

---

## AI use declaration (Writer A compiles; everyone contributes)
Required by the brief: a separate section declaring AI use, **with sample prompts and sample outputs**.
- Source: `docs/AI_USE_LOG.md` (Juns's entries are already there; each writer adds theirs). Writer A compiles them into this section.
- Format suggestion: a table with columns *Member · Tool · Purpose · Sample prompt (verbatim) · Summary of the output · What we verified or changed*.
- State what AI was **not** used for (AutoML, model search) and how outputs were checked (tests, reruns, comparison with the original notebook).

## References
APA 7, alphabetical, hanging indent; copy from file 6. Only include references actually cited in the text.

## Appendices (do not count towards the words – confirm with the lecturer)
A. Full trigger log (`reports/monitoring/trigger_log.md`). B. Extra figures (Figure A1 SHAP summary; also the SHAP local explanation and PSI heatmap as A2, A3 if used). C. Repository structure and run instructions. D. Individual contribution table.

## Final checklist before submission
- [ ] Every number matches `reports/` (Juns checks).
- [ ] Every citation is in file 6, cited for the listed claim; no reference without an in-text citation.
- [ ] Figures and tables numbered, captioned, and referred to in the text.
- [ ] Original notebook credited (Preda, 2021) and the Kaggle dataset cited.
- [ ] Limitations stated honestly (two days, synthetic scenarios, shared validation slice, label delay, local MLflow).
- [ ] AI declaration with sample prompts and outputs.
- [ ] Word count 4,000–5,000 (state it on the title page).
- [ ] Repository link works for the marker (make the repository public or add the lecturer, as instructed).
- [ ] `_team_onboarding/` deleted from the repository before the final submission.
