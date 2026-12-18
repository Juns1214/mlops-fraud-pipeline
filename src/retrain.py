"""Challenger retraining and promotion gate (requirement 8, "updated model version").

Runs for every batch whose trigger decision is RETRAIN or PERFORMANCE_ALERT:
  1. split the batch by time: older part -> extra training data,
     newest `holdout_frac` -> unseen holdout for the gate;
  2. refit the champion's model family on
     train + earlier labelled production batches + older part (recent rows up-weighted);
  3. choose its operating threshold on the validation slice (same rule as the champion);
  4. gate: holdout PR-AUC >= champion's, and no large regression on the validation slice;
  5. register the challenger in MLflow; the best passing one gets alias `challenger`.
Nothing is promoted automatically: `python -m src.promote --approve` is a human step.
"""
from __future__ import annotations

import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import BATCH_DIR, PROCESSED_DIR, SCENARIO_DIR, REPORTS_DIR, load_params, read_json, set_seed, write_json
from src.features import make_xy
from src.inference import load_model
from src.metrics import classification_metrics
from src.models import build_model, predict_proba
from src.threshold import select_threshold, threshold_table
from src.tracking import flat, git_commit, setup_mlflow

NATURAL_ORDER = ["prod_1", "prod_2", "prod_3", "prod_4"]


def history_for(batch: str, params: dict) -> list[str]:
    """Labelled production batches that arrived before `batch`."""
    if batch in NATURAL_ORDER:
        return NATURAL_ORDER[:NATURAL_ORDER.index(batch)]
    base = params["scenarios"]["base_batch"]  # scenarios are modified copies of prod_1
    return NATURAL_ORDER[:NATURAL_ORDER.index(base)]


def split_recent(df: pd.DataFrame, holdout_frac: float):
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    cut = int(len(df) * (1 - holdout_frac))
    return df.iloc[:cut], df.iloc[cut:]


def fit_challenger(model_family, params, train_df, weights, seed):
    cfg = params["train"][model_family]
    model = build_model(model_family, cfg, seed)
    X, y = make_xy(train_df, params)
    if model_family == "logistic_regression":
        model.fit(X, y, clf__sample_weight=weights)
    else:
        model.fit(X, y, sample_weight=weights)
    return model


def gate(champ_hold, chal_hold, champ_val_pr, chal_val_pr, params) -> dict:
    r = params["retrain"]
    checks = {
        "holdout_pr_auc_not_worse": chal_hold["pr_auc"] >= champ_hold["pr_auc"] + r["min_pr_auc_gain"],
        "validation_no_large_regression": chal_val_pr >= champ_val_pr * (1 - r["max_valid_regression"]),
    }
    return {"passed": all(checks.values()), "checks": checks}


def main() -> int:
    params = load_params()
    seed = params["project"]["seed"]
    set_seed(seed)
    r_cfg = params["retrain"]
    decisions = read_json(REPORTS_DIR / "monitoring" / "trigger_decisions.json")
    candidates = [d for d in decisions if d["retrain_candidate"]]
    out_dir = REPORTS_DIR / "retraining"
    if not candidates:
        write_json(out_dir / "retraining_summary.json", {"candidates": [], "note": "no batch triggered retraining"})
        print("No retraining triggered.")
        return 0

    champion, champ_thr, champ_ver = load_model(params, "champion")
    meta = read_json(REPORTS_DIR.parent / "models" / "champion_meta.json")
    family = meta["model_family"]
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    X_va, y_va = make_xy(valid, params)
    champ_val_pr = classification_metrics(y_va, predict_proba(champion, X_va), champ_thr)["pr_auc"]
    review_cost = params["threshold"]["review_cost"]

    setup_mlflow(params)
    client = MlflowClient()
    reg = params["project"]["registered_model"]
    results = []
    for d in candidates:
        batch = d["batch"]
        df = pd.read_parquet((SCENARIO_DIR if batch.startswith("scn_") else BATCH_DIR) / f"{batch}.parquet")
        recent, holdout = split_recent(df, r_cfg["holdout_frac"])
        hist = [pd.read_parquet(BATCH_DIR / f"{b}.parquet") for b in history_for(batch, params)]
        train_df = pd.concat([train, *hist, recent], ignore_index=True)
        weights = np.r_[np.ones(len(train_df) - len(recent)), np.full(len(recent), r_cfg["recent_weight"])]

        with mlflow.start_run(run_name=f"challenger_{family}_{batch}") as run:
            mlflow.set_tags({"stage": "retraining", "trigger_batch": batch, "trigger_status": d["status"],
                             "trigger_reasons": "; ".join(d["reason_codes"]), "parent_champion_version": champ_ver,
                             "git_commit": git_commit(), "model_family": family})
            mlflow.log_params({f"{family}.{k}": v for k, v in params["train"][family].items()})
            mlflow.log_params({"training_slices": ",".join(["train", *history_for(batch, params), f"{batch}[older {1 - r_cfg['holdout_frac']:.0%}]"]),
                               "n_train": len(train_df), "recent_weight": r_cfg["recent_weight"], "seed": seed})
            model = fit_challenger(family, params, train_df, weights, seed)

            p_val = predict_proba(model, X_va)
            table = threshold_table(y_va, p_val, valid["Amount"].to_numpy(), review_cost, params["threshold"]["grid_step"])
            op = select_threshold(table, params["threshold"]["min_recall"])
            chal_val_pr = classification_metrics(y_va, p_val, op["threshold"])["pr_auc"]

            X_ho, y_ho = make_xy(holdout, params)
            amt = holdout["Amount"].to_numpy()
            champ_ho = classification_metrics(y_ho, predict_proba(champion, X_ho), champ_thr, amt, review_cost)
            chal_ho = classification_metrics(y_ho, predict_proba(model, X_ho), op["threshold"], amt, review_cost)
            g = gate(champ_ho, chal_ho, champ_val_pr, chal_val_pr, params)

            mlflow.log_metrics({"operating_threshold": op["threshold"], "val_pr_auc": chal_val_pr,
                                **flat("holdout_challenger", chal_ho), **flat("holdout_champion", champ_ho),
                                "gate_passed": float(g["passed"])})
            sig = infer_signature(X_ho.head(200), predict_proba(model, X_ho.head(200)))
            mlflow.sklearn.log_model(model, artifact_path="model", signature=sig, input_example=X_ho.head(3))

        mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", reg)
        for k, v in {"operating_threshold": op["threshold"], "model_family": family, "trigger_batch": batch,
                     "gate_passed": g["passed"], "trained_on": "train+" + "+".join(history_for(batch, params) + [batch + "_older"])}.items():
            client.set_model_version_tag(reg, mv.version, k, str(v))

        res = {"trigger_batch": batch, "trigger_status": d["status"], "kind": d["kind"],
               "version": int(mv.version), "run_id": run.info.run_id, "operating_threshold": op["threshold"],
               "n_train": len(train_df), "holdout_rows": len(holdout), "holdout_frauds": int(y_ho.sum()),
               "champion_holdout": {k: champ_ho[k] for k in ("pr_auc", "recall", "precision", "total_cost")},
               "challenger_holdout": {k: chal_ho[k] for k in ("pr_auc", "recall", "precision", "total_cost")},
               "champion_valid_pr_auc": champ_val_pr, "challenger_valid_pr_auc": chal_val_pr, "gate": g}
        results.append(res)
        print(f"{batch:<20} v{mv.version}  holdout PR-AUC champion {champ_ho['pr_auc']:.3f} -> challenger "
              f"{chal_ho['pr_auc']:.3f}  gate {'PASSED' if g['passed'] else 'FAILED'}")

    passed = [r for r in results if r["gate"]["passed"]]
    recommended = None
    if passed:
        # Prefer a challenger triggered by real (natural) data, then the largest holdout gain.
        recommended = max(passed, key=lambda r: (r["kind"] == "natural",
                                                 r["challenger_holdout"]["pr_auc"] - r["champion_holdout"]["pr_auc"]))
        client.set_registered_model_alias(reg, "challenger", recommended["version"])

    summary = {"champion_version": champ_ver, "model_family": family, "candidates": results,
               "recommended_challenger": recommended and recommended["version"],
               "status": "awaiting_human_approval" if recommended else "no_challenger_passed_gate",
               "next_step": "python -m src.promote --approve" if recommended else "keep champion; investigate data"}
    write_json(out_dir / "retraining_summary.json", summary)
    print("Recommended challenger:", recommended and f"v{recommended['version']} (from {recommended['trigger_batch']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
