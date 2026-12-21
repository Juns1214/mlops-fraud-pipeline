# 3. Decision log

Every design decision we made, with the options considered, the choice and the reason. The
report should explain the important ones (marked ★): the rubric rewards *justified* choices,
and an explained trade-off scores better than a choice with no reason given.

| Format | Each entry: **Decision** · Options considered · **Chosen** · Why · Evidence |
|---|---|

---

## What we tested before deciding (summary)

Every setting below was chosen by comparing options on our data, not by default. Use this table to
find the decision and the full numbers quickly.

| What was tested | Options compared | Result | Chosen | Details |
|---|---|---|---|---|
| Baseline notebook | Janio Bachmann, Preda, joparga3, the DataCamp notes from the brief | Preda's has one clear linear flow, and its weaknesses match the brief's requirements | Preda (2021) | D1 |
| How good the notebook's evaluation was | As written vs scored from probabilities vs our time split | ROC-AUC 0.853 → 0.910 → 0.970 (PR-AUC 0.817) | Rebuild the evaluation | D2, stage 8 |
| Data split | Shuffled vs time-ordered; by row share vs by clock hours | Time order is realistic; row share gives equal-size batches | 50 / 15 / 35 by row share | D3, stage 3 |
| Models | Logistic regression, random forest, XGBoost | Validation PR-AUC 0.833 / 0.822 / 0.823 (differences within noise) | All three tracked | D6, stage 5 |
| How to pick the champion | Highest PR-AUC (would pick logistic regression) vs lowest business cost | Cost €6,161 / €5,902 / **€5,478** | XGBoost, by cost | D7, stage 5 |
| Decision threshold | Default 0.5 vs cost-optimal with recall ≥ 70% | 0.5: €5,947 · 0.16: €5,478, recall 0.838 → 0.879 | 0.16 | D9, stage 6 |
| Alert review cost | €1, €2.50 and €5 per alert (range of Bahnsen et al., 2013) | Threshold 0.16 every time; only total cost changes | €5 (conservative) | D8, stage 6b |
| Imbalance handling | None, mild weight ×10, full weight ×529, undersampling, SMOTE (3 seeds each) | Mild weight: best PR-AUC 0.830 ± 0.006 among the low-cost options | Mild class weight ×10 | D10, stage 7 |
| Drift reference | Training data (day 1) vs validation slice | Healthy batches: 38–45% "drift" vs 10–14% | Validation slice; `hour` excluded | D11, stage 11 |
| Drift statistic | KS test vs PSI | KS flags tiny differences with ~25,000 rows | PSI for decisions, KS reported | D11 |
| Trigger levels | Brief's example (10% PR-AUC drop, 30% drift share) vs our data | Single-batch PR-AUC is noisy (prod_4 interval 0.46–0.79) | 20% PR-AUC drop; 30% warning, 50% retrain | D18, stage 12 |
| Replacing the model | Automatic swap vs challenger + gate + human approval | 3 challengers, only 1 passed the gate | Gate + human approval | D14, stage 13 |
| Data source for automation | OpenML copy vs Zenodo copy vs Kaggle login | OpenML has no `Time` column | Zenodo (checksum = Kaggle file) | D15, stage 1 |
| Calibration slice | Separate slice vs shared validation slice | Splitting would leave about 50 frauds per slice, making the threshold noisier | Shared slice, stated as a limitation | D17 |
| Platform for official numbers | Native Windows vs Linux (CI, Docker) | Same decisions; XGBoost figures differ slightly on Windows | Linux | D21 |

### D1 ★ Which notebook is the "original workflow"
- **Options:** Janio Bachmann (most voted, ~15k votes); **Gabriel Preda "Credit Card Fraud Detection Predictive Models"** (2nd most voted, ~4.6k votes, Gold medal); joparga3 (LR only); the DataCamp Colab notes linked in the brief.
- Direct link: https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models  
- **Chosen:** Preda (Version 34, 1 April 2021).
- **Why:** One clean linear flow that maps easily onto pipeline stages; uses tree models that suit a laptop CPU; its weaknesses match the brief's requirements one to one (random split, ROC-AUC only, raw `Time`, fixed 0.5, no tracking or monitoring). Janio Bachmann was already used by a public sample repository; the Colab notes run on small sample CSVs with outdated library calls.
- **Evidence:** `notebooks/README.md`, `notebooks/baseline_gpreda_original.ipynb` (unchanged copy).

### D2 ★ Prove the notebook's weaknesses with numbers
- **Chosen:** re-run its Random Forest exactly as written, then correct it step by step (`src/baseline_replica.py`).
- **Why:** The replica reproduces the published 0.8529 exactly, then shows that the notebook computed ROC-AUC from 0/1 predictions (0.853 vs 0.910 from probabilities). A measured weakness is stronger than a described one.
- **Evidence:** `reports/training/baseline_replica.json`.

### D3 ★ Time-based split, 50 / 15 / 35
- **Options:** shuffled random split (notebook); stratified random split; **time-ordered split**.
- **Chosen:** first 50% of transactions = train (exactly day 1, hours 0–23.5), next 15% = validation (99 frauds), last 35% = four production batches of about 24,920 rows.
- **Why:** The brief (section 10) asks for time-based batches and says random splitting must not be the only strategy; production data always comes from the future. 50/15 was chosen so validation holds close to 100 frauds (a 60/15 split gave only 38). Four batches keep 21–44 frauds each.
- **Evidence:** `reports/data/ingestion_summary.json`.

### D4 Drop raw `Time`; add hour of day and log amount
- **Why:** Raw `Time` is "seconds since the file started", which has no meaning for a new batch. Hour of day keeps the daily pattern; log(1 + Amount) tames the long right tail.
- **Limitation:** `hour` is learned from one day only.

### D5 ★ Validation rules and what happens on failure
- **Chosen:** Pandera schema (columns, types, nulls, ranges, labels) + dataset checks (rows, duplicate share, fraud rate); raw data failure stops the pipeline; batch failure → QUARANTINE (not scored).
- **Why:** Requirement R6. Bounds are deliberately wide (e.g. V1–V28 within ±150 when the observed maximum is about 120) so they catch corruption without rejecting genuine outliers. Duplicates (0.38%) are kept because they may be genuine repeat payments, but are reported.
- **Why Pandera, not Great Expectations:** schemas are plain Python next to the code, it reports every failure at once (`lazy=True`), and it is light enough to test with pytest.

### D6 Three explicitly configured models, no AutoML
- **Chosen:** logistic regression (simple reference), random forest with the notebook's own settings (the baseline), XGBoost (improved model). All hyperparameters fixed in `params.yaml`.
- **Why:** The brief asks for a baseline and at least two runs; the lecturer banned AutoML. Keeping the notebook's RF settings makes the before/after comparison fair.

### D7 ★ Champion chosen by business cost, not PR-AUC
- **Options:** best PR-AUC (would have picked logistic regression, 0.833); **lowest validation cost at each model's own threshold**.
- **Chosen:** cost → XGBoost (€5,478 vs RF €5,902 vs LR €6,161).
- **Why:** The three PR-AUC values differ by about 0.01, which is within noise with only 99 validation frauds. Cost reflects requirement R4 directly. LR's best threshold also sat on the edge of the search grid (0.99), a sign of poorly calibrated scores.

### D8 ★ Cost model
- **Chosen:** a missed fraud costs its transaction amount; every alert (true or false) costs €5 of analyst review.
- **Why:** Uses the information the dataset itself suggests (the Kaggle description says `Amount` "can be used for example-dependant cost-sensitive learning"). €5 is an assumption, stated openly; the same rule is used for the champion and every challenger.
- **Support:** the same cost matrix (missed fraud = transaction amount, every alert = fixed administrative cost) is used by Bahnsen et al. (2013), who take €2.50 as their main value and test €1–€5. Our €5 is the upper, more conservative end of that range.
- **Checked:** the `cost_sensitivity` stage re-chooses the threshold at €1, €2.50 and €5 and shows how much it would cost to keep 0.16 under each assumption (`reports/training/cost_sensitivity.md`). Result: the threshold stays at 0.16 at all three values; only the total cost changes (€4,914 / €5,125 / €5,478).

### D9 ★ Threshold rule: minimum cost with recall ≥ 70%
- **Why:** Pure cost minimisation could, in principle, accept missing many small frauds. The recall floor keeps detection meaningful. Result: 0.16 instead of 0.5.
- **Limitation:** the threshold is sensitive to single high-value frauds (step in the cost curve at 0.16).

### D10 ★ Imbalance handling: mild class weighting (×10)
- **Options compared (3 seeds each):** none, mild weight ×10, full weight ×529, random undersampling 1:10, SMOTE 1:10.
- **Chosen:** mild weight. Best PR-AUC (0.830 ± 0.006) and the highest recall among the low-cost options.
- **Why not SMOTE:** about 1% cheaper only because it catches fewer frauds (recall 0.835 vs 0.879), and it creates synthetic PCA rows whose realism cannot be checked. **Why not undersampling:** throws away 98% of legitimate data and is the least stable (cost SD €146).
- **Insight:** resampling mainly shifts the decision boundary; our cost-based threshold already does that on purpose.

### D11 ★ Drift reference = validation slice; PSI as the decision statistic; `hour` excluded
- **Options:** compare batches with the training data; **compare with the validation slice**.
- **Chosen:** validation slice.
- **Why:** Against the day-1 training data, even healthy windows show 38–45% "drifted" features, because the PCA components follow time-of-day patterns; every batch would trigger. Against the validation slice (closer in time, and the data on which the champion was verified) natural batches show 10–14%.
- **PSI rather than KS for decisions:** with ~25,000 rows per batch, KS flags differences far too small to matter. PSI > 0.2 counts a feature as drifted (practitioners commonly treat 0.10–0.25 as moderate and > 0.25 as significant change). KS p-values are still recorded.
- **`hour` excluded:** a 3-hour batch always differs from a 24-hour reference.
- **Evidence:** `reports/monitoring/drift_calibration.json`.

### D12 ★ Labelled synthetic scenarios for the trigger tests
- **Why:** Two days of data cannot show long-term drift. Five controlled copies of prod_1, each designed to trigger one rule, prove the rules work (brief section 13 table). They are clearly labelled `scn_` and never used to train the champion.

### D13 Not using the brief's simulated dataset
- The link in brief section 10 points to the Fraud Detection Handbook simulator: different columns (customer and terminal IDs, 183 days, ~0.84% fraud), **no V1–V28**. A model trained on the Kaggle data cannot score it. Listed as future work. Evidence: `notebooks/README.md`.

### D14 ★ What happens when the trigger fires: challenger + gate + human approval
- **Options:** decision log only; automatic retrain and replace; **challenger + gate + human approval**.
- **Chosen:** challenger trained on recent labelled data (recent rows ×5), gated on the newest unseen half of the triggering batch and on a no-forgetting check, then promoted only when a person runs `src/promote.py --approve`; rollback available.
- **Why:** Automatic replacement risks retraining on bad or noisy data. The results justify the gate: two of three challengers were not better and were rejected.

### D15 Data source: Zenodo copy of the Kaggle file
- OpenML's copy has no `Time` column. The Zenodo record (listed in the brief) is byte-identical to the Kaggle file (same MD5), needs no login, and works in GitHub Actions.

### D16 ★ Tool choices
| Need | Chosen | Not chosen and why |
|---|---|---|
| Orchestration | **DVC** (`dvc.yaml`) | Airflow/Prefect/Kubeflow need servers; DVC also gives data lineage (`dvc.lock`) and runs on Windows |
| Tracking + registry | **MLflow** (local SQLite) | A shared server would suit a real team; local is enough for a prototype |
| Data validation | **Pandera** | Great Expectations is heavier to configure |
| Drift | **own PSI/KS** for decisions + **Evidently** HTML for humans | Evidently alone hides the exact rule; our own code is testable |
| Explainability | **SHAP** | Works with tree models; global and local explanations |
| Environment | **pinned requirements + Docker (built and run in CI)** | Docker Desktop is heavy on a 16 GB laptop, so CI builds the image and reruns the full pipeline inside it |
| Automation | **GitHub Actions** (CI + weekly monitoring) | Free, and shows another machine can rerun everything |

### D17 ★ Validation slice used for both model selection and threshold (kept on purpose)
- **Options:** split validation into a selection slice and a calibration slice; **keep one slice**.
- **Chosen:** keep one slice and state the limitation.
- **Why:** Splitting would leave about 50 frauds per decision, making the threshold even noisier. Validation metrics may therefore be slightly optimistic; the production batches, not used to train, choose or threshold the champion, give an out-of-time estimate of the fixed model. They are not independent of the drift trigger levels, which were set from their natural drift (D18).

### D18 ★ Trigger thresholds
- **PR-AUC drop 20%** (brief example: 10%): single-batch PR-AUC is noisy; prod_4's 90% interval spans 0.46–0.79.
- **Recall floor 0.60**, **minimum 10 labelled frauds** before performance rules apply.
- **Drift warning 30%, retrain 50%** of features: about 2× and 4× the natural level.
- **Prediction PSI 0.25**: upper end of the "moderate change" band.
- Fraud rate and cost per 1,000 transactions are **reported but do not trigger alone**.

### D19 Scenario framing
- Fictional European payment provider **Nordlys Pay**, amounts in euros (the data are European card transactions from September 2013). Separate from any individual assignment framing.

### D20 Batch scoring, not a real-time API
- The brief describes batches arriving regularly; a web API would add things to explain without earning marks. Listed as future work in the model card.

### D21 ★ Official numbers come from a Linux runtime
- **Options:** quote whatever each member's laptop produces, or fix one platform as the reference.
- **Chosen:** the Linux results committed in `reports/`, reproduced by GitHub Actions on every push, both directly and inside the Docker image.
- **Why:** a native Windows run gave the same decisions (champion, all nine trigger outcomes, gate results) but slightly different XGBoost figures (threshold 0.08 vs 0.16, PR-AUC 0.829 vs 0.823), even with the same seeds, data and package versions; logistic regression and random forest matched exactly. We ruled out the data, the seeds, the CPU thread count and the package versions; the likely cause is that XGBoost's Windows and Linux builds round floating-point arithmetic differently. Pinned versions are therefore not enough on their own; the platform is part of the environment.
- **Evidence:** README "Reproducing the exact numbers"; file 4, step 5; CI job "Docker image builds and tests pass inside it".
