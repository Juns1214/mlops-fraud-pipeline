"""Re-run the gpreda notebook's RandomForest set-up and show, with numbers,
why its evaluation is not fit for an operational decision.

Compared side by side (same RandomForest settings):
  A. notebook as written: shuffled random split, raw Time as a feature,
     ROC-AUC computed from hard 0/1 predictions;
  B. same split, ROC-AUC and PR-AUC from probabilities;
  C. this project's time-based split and features (train -> valid).
Results go to MLflow experiment `baseline-notebook-replica` and
reports/training/baseline_replica.json.
"""
from __future__ import annotations

import sys

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DIR, ROOT, TRAINING_REPORTS_DIR, load_params, write_json
from src.features import make_xy
from src.tracking import setup_mlflow

NB_PREDICTORS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def notebook_rf(seed=2018):
    return RandomForestClassifier(n_jobs=-1, random_state=seed, criterion="gini", n_estimators=100)


def main() -> int:
    params = load_params()
    setup_mlflow(params)
    mlflow.set_experiment("baseline-notebook-replica")
    df = pd.read_csv(ROOT / params["data"]["raw_path"])

    # Notebook split: 20% test, then 20% of the rest as validation, shuffled, not stratified.
    train_df, _test_df = train_test_split(df, test_size=0.20, random_state=2018, shuffle=True)
    train_df, valid_df = train_test_split(train_df, test_size=0.20, random_state=2018, shuffle=True)
    clf = notebook_rf().fit(train_df[NB_PREDICTORS], train_df["Class"])
    hard = clf.predict(valid_df[NB_PREDICTORS])
    prob = clf.predict_proba(valid_df[NB_PREDICTORS])[:, 1]
    y = valid_df["Class"]

    a = {"setup": "A_notebook_as_written", "split": "random shuffled", "uses_raw_time": True,
         "roc_auc": roc_auc_score(y, hard), "pr_auc": None, "recall_at_0.5": recall_score(y, hard),
         "note": "ROC-AUC from hard 0/1 predictions (as in the notebook)"}
    b = {"setup": "B_same_split_probabilities", "split": "random shuffled", "uses_raw_time": True,
         "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
         "recall_at_0.5": recall_score(y, hard), "note": "same model, metrics from probabilities"}

    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    X_tr, y_tr = make_xy(tr, params)
    X_va, y_va = make_xy(va, params)
    clf_t = notebook_rf().fit(X_tr, y_tr)
    p_t = clf_t.predict_proba(X_va)[:, 1]
    c = {"setup": "C_time_based_split", "split": "time ordered (train -> valid)", "uses_raw_time": False,
         "roc_auc": roc_auc_score(y_va, p_t), "pr_auc": average_precision_score(y_va, p_t),
         "recall_at_0.5": recall_score(y_va, (p_t >= 0.5).astype(int)),
         "note": "this project's split and features; no future data in training"}

    rows = [a, b, c]
    for r in rows:
        with mlflow.start_run(run_name=r["setup"]):
            mlflow.set_tags({"split": r["split"], "note": r["note"]})
            mlflow.log_params({"uses_raw_time": r["uses_raw_time"], "n_estimators": 100, "criterion": "gini"})
            mlflow.log_metrics({k: float(r[k]) for k in ("roc_auc", "pr_auc", "recall_at_0.5") if r[k] is not None})
    write_json(TRAINING_REPORTS_DIR / "baseline_replica.json", rows)
    print(pd.DataFrame(rows)[["setup", "roc_auc", "pr_auc", "recall_at_0.5"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
