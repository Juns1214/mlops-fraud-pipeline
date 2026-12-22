# 7. Demo script (8–10 minutes)

## 7.1 Slides or live demo? Both – short slides, live where it proves something

The brief asks for a "presentation or demo" of 8–10 minutes, and the rubric rewards a
"clear, professional demo". Use a **short deck (8 slides)** to carry the story and the numbers,
and switch to **live screens only where seeing it run is the evidence** (DVC, a rejected batch,
MLflow, promotion, GitHub Actions). Do **not** train models live: the full pipeline takes
about 10 minutes.

- **One laptop drives everything:** Juns's laptop, with the pipeline already run. The other two
  speak while Juns clicks; this avoids hand-over delays.
- **Every live step has a backup screenshot** in the deck's appendix. If anything hangs, say
  "here is the same result from our last run" and move on.
- **Target 9:30**, leaving buffer under 10 minutes.
- **Link:** https://canva.link/m7ayr34uk1uedg8

### Slide plan

| # | Slide | Used by |
|---|---|---|
| 1 | Title: project name, Nordlys Pay, group members, repo link | Speaker 1 |
| 2 | The problem: notebook → operation; 8 new requirements (icons or a short list) | Speaker 1 |
| 3 | Before: `workflow_before.png` + replica numbers 0.853 → 0.910 → 0.970 | Speaker 1 |
| 4 | After: `workflow_after.png` + tool strip (Git, DVC, MLflow, Pandera, Evidently, SHAP, pytest, GitHub Actions, Docker) | Speaker 1 |
| 5 | Models and imbalance: Table of 3 models (cost) + `imbalance_comparison.png` + "threshold 0.16, not 0.5" | Speaker 2 |
| 6 | Monitoring results: `monitoring_drift_share.png` + the 5-scenario table (expected = got) | Speaker 3 |
| 7 | Retraining: 3 challengers, 1 passed the gate + "trigger starts a review, not a swap" | Speaker 3 |
| 8 | Limitations and lessons (3 bullets each) + thank you / questions | Speaker 3 |
| A1–A6 | Backup screenshots: `dvc dag`, rejected batch, MLflow compare, MLflow registry, promote output, GitHub Actions summary | – |

## 7.2 Before the demo (Juns, 15 minutes before)

- [ ] Pipeline already run on the laptop (`dvc repro` → "Data and pipelines are up to date").
- [ ] Champion is v1: if you tested promotion earlier, run `python -m src.promote --rollback` until `champion` points at v1.
- [ ] Terminal open in the repo folder, virtual environment active, font size enlarged (Ctrl + scroll).
- [ ] Browser tabs, in this order: (1) slides, (2) MLflow at http://127.0.0.1:5000 (`mlflow ui --backend-store-uri sqlite:///mlflow.db` running in a second terminal), (3) `reports/monitoring/evidently/scn_covariate_shift.html`, (4) GitHub → Actions → latest *Scheduled monitoring* run → Summary.
- [ ] Commands typed in advance in a text file to copy-paste (see each segment).
- [ ] Notifications off; close other apps.

---

## 7.3 Speaker 1 – Juns (0:00–3:15): the problem, the original notebook, the new workflow

**Slides 1–4 + live `dvc dag` / `dvc repro`.**

**[Slide 1 – Title]**
> "Good morning. We are [names]. Our project takes a popular Kaggle notebook for credit card fraud detection and reorganises it into an MLOps workflow for a fictional payment provider, Nordlys Pay."

**[Slide 2 – The problem]**
> "Nordlys Pay has a fraud model that works in a notebook. Before it can be used in operation, the business has eight new requirements: new batches of transactions arrive regularly, fraud patterns change, fraud is very rare, missing a fraud costs more than a false alarm, the work must be reproducible, bad data must be caught, experiments must be tracked, and retraining must be justified. The notebook meets none of these."

**[Slide 3 – Before]**
> "We chose Gabriel Preda's notebook, the second most-voted notebook on this dataset. It loads the data, shuffles it, trains five models and prints ROC-AUC. We re-ran its random forest exactly as written and got 0.853 – the same number the notebook publishes. But the notebook computed ROC-AUC from 0/1 predictions. Scored properly from probabilities, the same model gets 0.910. So the original evaluation was not only incomplete – it was wrong. It also shuffled the data, which lets the model learn from the future."

**[Slide 4 – After]**
> "This is our reorganised workflow. There are two paths. The training path validates the data, splits it by time, trains three models, tracks them in MLflow, picks a cost-based threshold and registers the champion. The production path takes each new batch, validates it, scores it with the registered champion, checks drift and performance, and decides whether to warn, review or retrain. DVC runs the stages, MLflow tracks experiments and models, Pandera validates data, Evidently and our own PSI code monitor drift, and GitHub Actions reruns everything on every push."

**[Switch to terminal – live]**
```powershell
dvc dag
dvc repro
```
> "Here is the pipeline as DVC sees it: eleven stages, each with defined inputs and outputs. If I run `dvc repro` now, DVC checks the hashes and reports that nothing has changed, so nothing reruns. If someone changes a setting in `params.yaml`, only the affected stages rerun. Every setting – split sizes, the review cost, the drift thresholds – lives in that one file."

**Hand-over:**
> "[Speaker 2] will now show how we check the data and choose the model."

---

## 7.4 Speaker 2 – Writer A (3:15–6:15): data validation, models, threshold, imbalance

**Live rejected batch → MLflow → Slide 5.**

**[Terminal – live]**
```powershell
python -m src.inference --input data/scenarios/scn_bad_quality.parquet --output bad.csv
```
> "First, data quality. Every file and every new batch is checked by Pandera before anything else: the right columns, numeric types, no missing values, sensible ranges and valid labels. This batch contains missing values, negative amounts and impossible values, so it is rejected and never scored. In our monitoring, a batch like this is quarantined and sent back to the data team."

**[MLflow tab – Experiments → nordlys-fraud-detection → tick the three training runs → Compare]**
> "We split the data by time: day one for training, the next part for validation, and the last part as four production batches that are never used to train, choose or tune the model. We trained three models with fixed settings – no AutoML: logistic regression as a simple reference, random forest with the notebook's own settings, and XGBoost. Each run in MLflow records its settings, its metrics, its figures, the model file and even the git commit."

> "Notice that logistic regression has the highest PR-AUC, 0.833. But the three models differ by only about 0.01, and the validation period has only 99 frauds, so that difference is mostly noise. We chose the champion by business cost instead: a missed fraud loses its amount, and every alert costs five euros of analyst time. XGBoost has the lowest cost, €5,478."

**[Slide 5 – Models and imbalance]**
> "Two more decisions. The threshold: instead of 0.5, we pick the cheapest threshold that still catches at least 70% of fraud. That is 0.16, which catches more fraud and lowers the cost from €5,947 to €5,478. And class imbalance: fraud is 0.17% of transactions, so we compared five strategies – no weighting, two class weights, undersampling and SMOTE – each with three seeds. Mild class weighting gave the best PR-AUC. SMOTE looked slightly cheaper only because it caught fewer frauds, and undersampling threw away 98% of the data. The lesson is that resampling mainly moves the decision boundary, which our cost-based threshold already does on purpose."

**[MLflow tab – Models → nordlys-fraud-detector]**
> "The champion is registered here as version 1 with the alias 'champion'. Our scoring code loads whatever model has that alias, so changing the model never needs a code change."

**Hand-over:**
> "[Speaker 3] will show what happens after deployment, when the data starts to change."

---

## 7.5 Speaker 3 – Writer B (6:15–9:30): monitoring, retraining, reproducibility, limitations

**Slide 6 → Evidently → Slide 7 → live promote → GitHub Actions → Slide 8.**

**[Slide 6 – Monitoring results]**
> "For each batch we measure six kinds of change: feature drift with PSI, the amount feature on its own, the model's score distribution, the fraud rate, performance once labels arrive, and the business cost. Because two days of data cannot show long-term drift, we also made five labelled test batches, each designed to trigger one rule. All five gave exactly the expected decision: normal – OK; amounts tripled – a drift warning; fraud behaving like normal customers – a performance alert; most features shifted – retrain; corrupted data – quarantine."

> "One design decision mattered a lot here. When we first compared batches with the training day, even healthy batches showed 38 to 45% of features 'drifting', because these anonymised features follow the time of day. Every batch would have triggered. Against the validation period, which is closer in time, the natural level is 10 to 14%. So we use the validation period as the reference and set the warning at 30% and retraining at 50%."

> "Two more findings. The concept-drift batch is invisible to drift statistics – only 10% of features moved – but recall dropped to zero. That is why we monitor performance as well as drift. And one real batch, prod_4, raised a performance alert; its confidence interval is very wide because it has only 21 frauds."

**[Evidently tab – 10 seconds]**
> "Evidently produces this visual report for each batch, feature by feature, for a human reviewer."

**[Slide 7 – Retraining]**
> "When an alert fires, we do not replace the model automatically. We train a challenger on recent labelled data and test it on the newest part of the batch it has never seen. It is promoted only if it is at least as good as the champion and has not forgotten older fraud patterns – and a person approves. Three batches triggered a challenger. Only one passed: after concept drift, PR-AUC went from 0.06 to 0.86. The prod_4 challenger was worse, and the covariate-shift challenger was no better. So two of three alarms did not justify a new model – the gate stopped an unnecessary change."

**[Terminal – live, then refresh MLflow Models page]**
```powershell
python -m src.promote --approve
```
> "Approving the challenger moves the 'champion' alias to the new version and keeps the old one as 'previous-champion', so a rollback is one command."

**[GitHub Actions tab – Scheduled monitoring summary]**
> "For reproducibility, every package is pinned and every run writes a manifest with the data fingerprint, settings and package versions. On every push, GitHub Actions runs our 64 tests on two Python versions, rebuilds the whole pipeline from scratch on a clean machine and builds a Docker image. It reproduced every number in our report. A scheduled run every Monday repeats the monitoring and publishes the decision here."

**[Slide 8 – Limitations and lessons]**
> "Our limitations: the data covers only two days, so long-term drift is simulated; we assume fraud labels arrive with each batch, which is not true in practice; and model selection and the threshold share one validation slice, so validation results may be slightly optimistic – the production batches give the honest estimate. Our three lessons: the original evaluation was wrong, not just incomplete; drift statistics need the right reference and must be combined with performance monitoring; and a retraining trigger should start a review, not an automatic swap. Thank you – we are happy to take questions."

**[After the demo – Juns, off screen]** `python -m src.promote --rollback` to restore v1.

---

## 7.6 Likely questions and who answers

| Question | Answer in one line | Who |
|---|---|---|
| Why not just use the best PR-AUC model? | Differences of 0.01 are noise with 99 frauds; cost reflects the business requirement directly | Speaker 2 |
| Why PSI and not the KS test? | With 25,000 rows KS flags tiny, meaningless differences; PSI measures the size of the shift | Speaker 3 |
| Why is the PR-AUC rule 20%, not the 10% in the brief? | One batch's PR-AUC is noisy (prod_4: 0.46–0.79), so 10% would fire on chance | Speaker 3 |
| Why didn't you use the simulated dataset in the brief? | Different columns (no V1–V28), so our model cannot score it; listed as future work | Speaker 1 |
| What happens when labels are delayed? | Drift and score monitoring still run without labels; performance rules wait for at least 10 labelled frauds | Speaker 3 |
| Is the €5 review cost realistic? | It is an assumption, stated openly in `params.yaml`. We re-chose the threshold at €1, €2.50 and €5 (the range in Bahnsen et al., 2013) and it stayed at 0.16; only the cost figure changes | Speaker 2 |
| How do we know it is reproducible? | A clean rerun on GitHub's servers gave identical results; the run manifest records versions and hashes | Juns |
| Did you use AutoML or copy the sample repositories? | No AutoML; every model is configured by hand. We read the samples for ideas but wrote our own code | Juns |

## 7.7 Rehearsal tips
- Rehearse once with a timer; each speaker should finish within 15 seconds of their slot.
- Speaker 1 and 3 run slightly long most often: if time is short, cut Speaker 1's DVC explanation to one sentence and Speaker 3's Evidently tab.
- Everyone should be able to answer any question in 7.6, not only their own.
