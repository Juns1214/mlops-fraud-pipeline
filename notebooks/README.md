# Baseline notebook (original workflow)

`baseline_gpreda_original.ipynb` is kept **unchanged** as the "original workflow" that this
project reorganises. It is not run by the pipeline.

| | |
|---|---|
| Notebook | *Credit Card Fraud Detection Predictive Models* |
| Author | Gabriel Preda (Kaggle user `gpreda`) |
| URL | https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models |
| Dataset | Credit Card Fraud Detection (Machine Learning Group, ULB) – https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Popularity | 2nd most-voted notebook on the dataset (Gold medal) at the time of selection |

## What the original workflow does

1. Loads `creditcard.csv`, checks missing values and class imbalance, and plots EDA.
2. Uses all 30 columns, **including raw `Time`**, as predictors.
3. Splits the data with a **shuffled random** `train_test_split` (64 / 16 / 20, not stratified).
4. Trains RandomForest, AdaBoost, CatBoost, XGBoost and LightGBM (+ 5-fold LightGBM).
5. Reports **ROC-AUC only**, and for RandomForest / AdaBoost / CatBoost the score is computed
   from hard 0/1 `predict()` outputs instead of probabilities.
6. Prints results in the notebook; nothing is saved, versioned or monitored.

## Weaknesses from an MLOps perspective and what this repository changes

| # | Weakness in the notebook | Change in this repository | Where |
|---|---|---|---|
| 1 | Cells run manually top-to-bottom | Modular stages orchestrated by DVC (`dvc repro`) | `src/`, `dvc.yaml` |
| 2 | No data validation | Pandera schema + dataset checks on raw data and every new batch | `src/validate.py` |
| 3 | Shuffled random split (trains on "future" data) | Time-ordered train / validation / production batches | `src/ingest.py` |
| 4 | Raw `Time` used as a feature | Replaced by hour-of-day; `Amount` log-transformed | `src/features.py` |
| 5 | ROC-AUC only, computed from hard labels | PR-AUC, ROC-AUC, precision, recall, F1, FPR, FNR, confusion matrix, cost | `src/metrics.py` |
| 6 | Fixed 0.5 decision threshold | Cost-based threshold with a minimum-recall constraint | `src/threshold.py` |
| 7 | No experiment tracking or saved model | MLflow runs + Model Registry (champion / challenger aliases) | `src/train.py` |
| 8 | No monitoring | Per-batch feature, prediction, target, performance and cost drift (PSI/KS + Evidently) | `src/monitor.py` |
| 9 | No retraining logic | Rule-based trigger, challenger retraining and gated promotion | `src/trigger.py`, `src/retrain.py` |
| 10 | Not reproducible (no pinned environment) | Pinned requirements, seeds, Dockerfile, GitHub Actions, README | repo root |

`src/baseline_replica.py` re-runs the notebook's RandomForest set-up on the same data to show
the effect of points 3 and 5 with numbers.

## What was kept from the notebook

- The dataset, target definition and the RandomForest configuration (100 trees, Gini).
- XGBoost as the stronger model family the notebook already identified.
- The observation that `Amount` and the PCA components (V17, V12, V14, V10, ...) carry most signal.

## Why the brief's "simulated transactions" dataset was not used for production batches

Section 10 of the briefing links to the *Fraud Detection Handbook* simulated dataset
(Le Borgne et al.). Its schema is different: `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`,
`TX_DATETIME`, 183 days, about 0.84% fraud, and **no V1–V28 components**. A model trained on
the Kaggle/ULB data therefore cannot score it, and comparing drift between the two datasets
would measure the difference between two unrelated datasets, not drift.

Instead:
- the four **natural** production batches are the last 35% of the Kaggle data in time order; and
- five **simulated** scenario batches (`data/scenarios/scn_*`) are controlled, labelled
  modifications of `prod_1` that test each trigger rule (`src/simulate_batches.py`).

The handbook dataset would suit future work: its 183 days and known fraud scenarios
(compromised terminals, compromised customer accounts) would allow genuine long-term drift
monitoring with a model trained on its own features.
