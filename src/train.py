"""Train, track, select and register the champion model (requirements 3, 4, 7).

For every model in params.yaml:
  1. fit on the oldest (train) slice;
  2. score the validation slice;
  3. choose a cost-based operating threshold on validation;
  4. log params, metrics, figures and the model to MLflow.
The model with the lowest validation business cost is registered in the MLflow Model
Registry and given the alias `champion`.
"""
from __future__ import annotations

import sys
import time

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import DATA_REPORTS_DIR, FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, TRAINING_REPORTS_DIR, load_params, read_json, set_seed, write_json
from src.features import feature_columns, make_xy
from src.metrics import classification_metrics
from src.models import build_model, predict_proba
from src.plots import confusion, pr_curves, threshold_tradeoff
from src.threshold import select_threshold, threshold_table
from src.tracking import flat, git_commit, setup_mlflow


def train_and_log(name, params, X_tr, y_tr, X_va, y_va, amt_va, extra_tags=None):
    """Fit one model and log everything to an MLflow run. Returns a result dict."""
    seed = params["project"]["seed"]
    cfg = params["train"][name]
    th_cfg = params["threshold"]
    model = build_model(name, cfg, seed)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model_family": name, "git_commit": git_commit(),
                         "split": "time-based", **(extra_tags or {})})
        mlflow.log_params({f"{name}.{k}": v for k, v in cfg.items()})
        mlflow.log_params({"n_train": len(X_tr), "n_valid": len(X_va),
                           "features": ",".join(X_tr.columns), "seed": seed,
                           "review_cost": th_cfg["review_cost"], "min_recall": th_cfg["min_recall"]})

        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        prob = predict_proba(model, X_va)

        table = threshold_table(y_va, prob, amt_va, th_cfg["review_cost"], th_cfg["grid_step"])
        op = select_threshold(table, th_cfg["min_recall"])
        m_default = classification_metrics(y_va, prob, 0.5, amt_va, th_cfg["review_cost"])
        m_op = classification_metrics(y_va, prob, op["threshold"], amt_va, th_cfg["review_cost"])

        mlflow.log_metrics({"fit_seconds": fit_s, "operating_threshold": op["threshold"],
                            **flat("val_default", m_default), **flat("val_op", m_op)})

        tag = name.replace("_", "-")
        tt_path = FIGURES_DIR / f"threshold_tradeoff_{tag}.png"
        threshold_tradeoff(table, op["threshold"], tt_path, f"{name}: threshold trade-off (validation)")
        cm_path = FIGURES_DIR / f"confusion_val_{tag}.png"
        confusion(m_op, cm_path, f"{name} @ {op['threshold']:.2f} (validation)")
        table_path = TRAINING_REPORTS_DIR / "thresholds" / f"threshold_table_{tag}.csv"
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(table_path, index=False)
        for p in (tt_path, cm_path, table_path):
            mlflow.log_artifact(str(p))

        signature = infer_signature(X_va.head(200), prob[:200])
        mlflow.sklearn.log_model(model, artifact_path="model", signature=signature,
                                 input_example=X_va.head(3))

    return {"name": name, "run_id": run.info.run_id, "model": model, "prob": prob,
            "operating_point": op, "val_default": m_default, "val_op": m_op, "fit_seconds": fit_s}


def select_champion(results: list[dict], metric: str) -> dict:
    """Lower is better for cost; higher is better for ranking metrics."""
    if metric == "total_cost":
        return min(results, key=lambda r: (r["val_op"]["total_cost"], -r["val_default"]["pr_auc"]))
    return max(results, key=lambda r: r["val_default"][metric])


def register_champion(best: dict, params: dict) -> int:
    client = MlflowClient()
    reg_name = params["project"]["registered_model"]
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", reg_name)
    client.set_registered_model_alias(reg_name, "champion", mv.version)
    client.set_model_version_tag(reg_name, mv.version, "operating_threshold", str(best["operating_point"]["threshold"]))
    client.set_model_version_tag(reg_name, mv.version, "model_family", best["name"])
    client.set_model_version_tag(reg_name, mv.version, "trained_on", "train")
    return int(mv.version)


def main() -> int:
    params = load_params()
    set_seed(params["project"]["seed"])
    setup_mlflow(params)

    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    X_tr, y_tr = make_xy(train, params)
    X_va, y_va = make_xy(valid, params)
    amt_va = valid["Amount"].to_numpy()
    raw_sha = read_json(DATA_REPORTS_DIR / "ingestion_summary.json")["raw_sha256"]

    results = []
    for name in params["train"]["models"]:
        r = train_and_log(name, params, X_tr, y_tr, X_va, y_va, amt_va,
                          extra_tags={"raw_sha256": raw_sha, "stage": "initial_training"})
        print(f"{name:<20} val PR-AUC {r['val_default']['pr_auc']:.4f}  "
              f"threshold {r['operating_point']['threshold']:.2f}  "
              f"recall {r['val_op']['recall']:.3f}  precision {r['val_op']['precision']:.3f}")
        results.append(r)

    best = select_champion(results, params["train"]["selection_metric"])
    version = register_champion(best, params)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best["model"], MODELS_DIR / "champion.joblib")
    meta = {
        "model_family": best["name"],
        "registered_model": params["project"]["registered_model"],
        "version": version,
        "alias": "champion",
        "run_id": best["run_id"],
        "features": feature_columns(params),
        "operating_threshold": best["operating_point"]["threshold"],
        "threshold_rule": best["operating_point"]["rule"],
        "validation_baseline": best["val_op"],
        "trained_on": ["train"],
    }
    write_json(MODELS_DIR / "champion_meta.json", meta)

    comparison = [{"model": r["name"], "run_id": r["run_id"], "fit_seconds": round(r["fit_seconds"], 2),
                   "val_pr_auc": r["val_default"]["pr_auc"], "val_roc_auc": r["val_default"]["roc_auc"],
                   "default_0.5": {k: r["val_default"][k] for k in ("precision", "recall", "f1", "alerts", "total_cost")},
                   "operating_threshold": r["operating_point"]["threshold"],
                   "operating": {k: r["val_op"][k] for k in ("precision", "recall", "f1", "fpr", "alerts", "total_cost")},
                   "champion": r is best} for r in results]
    write_json(TRAINING_REPORTS_DIR / "experiment_comparison.json", comparison)
    write_json(TRAINING_REPORTS_DIR / "champion.json", {k: v for k, v in meta.items()})
    pr_curves({r["name"]: (y_va, r["prob"]) for r in results}, FIGURES_DIR / "pr_curves_validation.png")
    print(f"Champion: {best['name']} -> registered as version {version} (alias 'champion')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
