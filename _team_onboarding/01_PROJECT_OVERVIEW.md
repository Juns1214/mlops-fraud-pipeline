# 1. Project overview

## 1.1 The assignment in one paragraph

MAI5023 MLOps final group project (40% of the module). We take a popular **Kaggle notebook**
for credit card fraud detection and **reorganise it into an MLOps workflow** that meets eight
new operational requirements: new batches arriving, fraud patterns changing, rare fraud,
different costs for different errors, reproducibility, data-quality checks, experiment
tracking and justified retraining. The marks are for the **workflow and the evidence**, not
for the highest accuracy. **AutoML is not allowed** (the lecturer said so explicitly).

Deliverables: GitHub repository, 4,000–5,000-word technical report, before/after workflow
diagrams, testing and monitoring evidence, an 8–10 minute demo, and a 500–800-word individual
reflection per member.

Marking: workflow reorganisation and architecture 20% · use of MLOps tools 20% · testing,
monitoring and retraining 20% · technical implementation 15% · reproducibility and documentation
15% · presentation and reflections 10%.

## 1.2 The story we tell

**Nordlys Pay** is a fictional European digital payment provider. Its data scientists built a
fraud model in a notebook. Before the model can be used in operations, the business needs to
know that it can be rerun, that bad data is caught, that every experiment is recorded, that the
model is judged with sensible metrics and costs, and that someone will notice when the world
changes and the model stops working. Our job was to turn the notebook into that workflow.

## 1.3 Before and after

| | Before (gpreda notebook) | After (our repository) |
|---|---|---|
| How it runs | Cells run by hand, top to bottom | `dvc repro` runs 11 stages in order and skips unchanged ones |
| Data checks | None | Pandera schema + dataset checks on raw data and every batch |
| Split | Shuffled random split (trains on "future" data) | Time-ordered: train → validation → 4 production batches |
| Features | Raw `Time` used as a feature | `Time` → hour of day; `Amount` → log(1 + Amount) |
| Metric | ROC-AUC only, partly computed from 0/1 labels | PR-AUC, recall, precision, F1, FPR, FNR, confusion matrix, cost, confidence intervals |
| Decision threshold | Fixed 0.5 | Cost-based (0.16) with a minimum recall of 70% |
| Imbalance handling | Not discussed | Five strategies compared; mild class weighting chosen |
| Tracking | Printed in the notebook | MLflow runs + Model Registry (champion / challenger) |
| Monitoring | None | Feature, key-feature, prediction, target, performance and cost drift per batch |
| Retraining | None | Rule-based trigger → challenger → promotion gate → human approval → rollback possible |
| Reproducibility | No pinned environment | Pinned packages, seeds, DVC lock, run manifest, Docker, GitHub Actions |

Diagrams: `docs/figures/workflow_before.png` and `docs/figures/workflow_after.png`.

## 1.4 Headline results (all from `reports/`)

- **Fix the original notebook's evaluation** The original notebook calculated ROC-AUC from hard fraud/not-fraud decisions instead of probability scores. This understated the Random Forest’s ROC-AUC: 0.853 instead of 0.910.

It also used a shuffled data split. We use a time-ordered split so the model is tested on later transactions, closer to real use. With our split and updated features, Random Forest scores 0.970 ROC-AUC and 0.817 PR-AUC. Several things changed, so we can’t attribute the improvement to the split alone.
- **Champion model:** XGBoost, chosen by lowest validation business cost (€5,478), operating
  threshold 0.16, recall 0.879 and precision 0.617 on validation.
- **Imbalance:** mild class weighting (each fraud counts ×10) gave the best PR-AUC (0.830).
- **Monitoring:** all five test scenarios produced exactly the expected decision
  (OK, DRIFT_WARNING, PERFORMANCE_ALERT, RETRAIN, QUARANTINE). One real batch (prod_4) raised a
  performance alert.
- **Retraining:** three batches triggered a challenger; only one passed the gate (concept-drift
  scenario, holdout PR-AUC 0.057 → 0.864). The other two were rightly rejected.
- **Reproducibility:** GitHub Actions rebuilt everything from scratch on a separate machine and
  got identical results.

## 1.5 Who does what

| Member | Role |
|---|---|
| Chong Jun Wei (Juns) | Repository, DVC, MLflow tracking and registry, training and cost-based threshold, CI/CD, Docker, integrating and pushing; checks every number in the report against `reports/` |
| Writer A | Data side: validation, time split, features, imbalance comparison, baseline replica, SHAP; report sections 1–5, AI declaration, reference list, Figures 1–2 |
| Writer B | Monitoring side: drift scenarios, drift monitoring, trigger, challenger gate, promotion/rollback, scheduled monitoring; report sections 6–10, figure and table numbering, screenshots (with Juns) |
| Everyone | Demo (see file 7), own reflection, own AI-use entries |

The split is explained in file 5, section 5.0.

## 1.6 Where things are in the repository

```
mlops-fraud-pipeline/
├── README.md            ← official project README (setup, tools, results, limitations)
├── params.yaml          ← every setting in one place
├── dvc.yaml / dvc.lock  ← the pipeline and its recorded hashes
├── src/                 ← one Python module per stage
├── tests/               ← 64 automated tests
├── notebooks/           ← the original gpreda notebook + why we chose it + why we did not use the simulated dataset
├── reports/             ← ALL evidence (official numbers; quote these, not your own run)
│   ├── data/            ←   validation, time split, scenario definitions
│   ├── training/        ←   model comparison, champion, thresholds, imbalance, replica, cost check, SHAP
│   ├── monitoring/      ←   trigger log, decisions, drift tables, Evidently report
│   ├── retraining/      ←   challenger results, promotion log
│   ├── figures/         ←   every figure for the report
│   └── run_manifest.json
├── docs/                ← model card, AI-use log, workflow diagrams
└── _team_onboarding/    ← this folder (delete before submission)
```
