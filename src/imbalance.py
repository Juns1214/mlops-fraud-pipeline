"""Imbalance-handling comparison (brief section 4 req. 3; lecturer: any
balancing method must be reported and justified).

Five ways of dealing with 0.19% fraud are compared on the champion model
family (XGBoost) with the same time-based split:
  none, mild class weight, full class weight, random undersampling, SMOTE.
Each strategy is trained with three seeds; validation PR-AUC and business
cost at its own cost-based threshold are averaged. Every strategy is an
MLflow run in the experiment `imbalance-handling`.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402

from src.config import FIGURES_DIR, PROCESSED_DIR, TRAINING_REPORTS_DIR, load_params, write_json  # noqa: E402
from src.features import make_xy  # noqa: E402
from src.metrics import classification_metrics  # noqa: E402
from src.models import build_model, predict_proba  # noqa: E402
from src.threshold import select_threshold, threshold_table  # noqa: E402
from src.tracking import git_commit, setup_mlflow  # noqa: E402


def resample(X, y, cfg: dict, seed: int):
    """Apply the strategy's sampler to the training data only."""
    sampler = cfg.get("sampler")
    if sampler is None:
        return X, y
    if sampler == "undersample":
        s = RandomUnderSampler(sampling_strategy=cfg["ratio"], random_state=seed)
    elif sampler == "smote":
        s = SMOTE(sampling_strategy=cfg["ratio"], random_state=seed)
    else:
        raise ValueError(f"unknown sampler {sampler}")
    return s.fit_resample(X, y)


def resolve_spw(value, y) -> float:
    if value == "balanced":
        return float((y == 0).sum() / (y == 1).sum())
    return float(value)


def main() -> int:
    params = load_params()
    cfg_imb = params["imbalance"]
    base_cfg = params["train"]["xgboost"]
    review_cost = params["threshold"]["review_cost"]

    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    X_tr, y_tr = make_xy(train, params)
    X_va, y_va = make_xy(valid, params)
    amt = valid["Amount"].to_numpy()

    setup_mlflow(params)
    mlflow.set_experiment("imbalance-handling")
    rows = []
    for name, cfg in cfg_imb["strategies"].items():
        per_seed = []
        for seed in cfg_imb["seeds"]:
            Xr, yr = resample(X_tr, y_tr, cfg, seed)
            model_cfg = dict(base_cfg, scale_pos_weight=resolve_spw(cfg["scale_pos_weight"], y_tr))
            model = build_model("xgboost", model_cfg, seed).fit(Xr, yr)
            prob = predict_proba(model, X_va)
            op = select_threshold(threshold_table(y_va, prob, amt, review_cost, params["threshold"]["grid_step"]),
                                  params["threshold"]["min_recall"])
            m = classification_metrics(y_va, prob, op["threshold"], amt, review_cost)
            m05 = classification_metrics(y_va, prob, 0.5, amt, review_cost)
            per_seed.append({"seed": seed, "train_rows": len(yr), "train_fraud_share": float(np.mean(yr)),
                             "pr_auc": m["pr_auc"], "threshold": op["threshold"], "recall": m["recall"],
                             "precision": m["precision"], "alerts": m["alerts"], "total_cost": m["total_cost"],
                             "recall_at_0.5": m05["recall"], "precision_at_0.5": m05["precision"]})
        df = pd.DataFrame(per_seed)
        row = {"strategy": name, **{k: v for k, v in cfg.items()},
               "train_rows": int(df["train_rows"].iloc[0]),
               "train_fraud_share_pct": round(100 * df["train_fraud_share"].iloc[0], 3)}
        for k in ("pr_auc", "recall", "precision", "alerts", "total_cost", "threshold", "recall_at_0.5", "precision_at_0.5"):
            row[f"{k}_mean"] = float(df[k].mean())
            row[f"{k}_sd"] = float(df[k].std(ddof=0))
        rows.append(row)
        with mlflow.start_run(run_name=f"xgboost_{name}"):
            mlflow.set_tags({"stage": "imbalance_comparison", "git_commit": git_commit()})
            mlflow.log_params({"strategy": name, "seeds": str(cfg_imb["seeds"]),
                               **{f"cfg.{k}": v for k, v in cfg.items()}})
            mlflow.log_metrics({k: v for k, v in row.items() if k.endswith(("_mean", "_sd"))})
        print(f"{name:<22} PR-AUC {row['pr_auc_mean']:.3f}±{row['pr_auc_sd']:.3f}  cost €{row['total_cost_mean']:,.0f}"
              f"  recall@0.5 {row['recall_at_0.5_mean']:.2f}  precision@0.5 {row['precision_at_0.5_mean']:.2f}")

    best_pr = max(r["pr_auc_mean"] for r in rows)
    for r in rows:
        r["within_noise_of_best"] = bool(best_pr - r["pr_auc_mean"] <= max(r["pr_auc_sd"], 0.01))
    write_json(TRAINING_REPORTS_DIR / "imbalance_comparison.json", rows)
    pd.DataFrame(rows).to_csv(TRAINING_REPORTS_DIR / "imbalance_comparison.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    names = [r["strategy"] for r in rows]
    a1.bar(names, [r["pr_auc_mean"] for r in rows], yerr=[r["pr_auc_sd"] for r in rows], capsize=4, color="#4c72b0")
    a1.set_ylim(0.6, 0.9)
    a1.set_title("Validation PR-AUC (mean ± SD over 3 seeds)")
    a2.bar(names, [r["total_cost_mean"] for r in rows], yerr=[r["total_cost_sd"] for r in rows], capsize=4, color="#c44e52")
    a2.set_title("Validation cost at each strategy's threshold (EUR)")
    costs = [r["total_cost_mean"] for r in rows]
    a2.set_ylim(min(costs) - 400, max(costs) + 300)
    for ax in (a1, a2):
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Imbalance handling for XGBoost (time-based split)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "imbalance_comparison.png", dpi=150)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
