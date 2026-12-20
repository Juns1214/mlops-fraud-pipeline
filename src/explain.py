"""Explainability for audit support (SHAP).

Global: which features drive fraud scores overall.
Local: why the highest-scoring validation transaction was flagged.
The top features are also saved so monitoring can watch them closely.
"""
from __future__ import annotations

import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, TRAINING_REPORTS_DIR, load_params, read_json, write_json  # noqa: E402
from src.features import make_xy  # noqa: E402
from src.tracking import setup_mlflow  # noqa: E402


def shap_values(model, X: pd.DataFrame, background: pd.DataFrame):
    if hasattr(model, "named_steps"):  # scaled logistic regression pipeline
        scaler, clf = model.named_steps["scale"], model.named_steps["clf"]
        expl = shap.LinearExplainer(clf, scaler.transform(background))
        vals = expl(scaler.transform(X))
        vals.feature_names = list(X.columns)
        vals.data = X.to_numpy()
        return vals
    return shap.TreeExplainer(model)(X)


def main() -> int:
    params = load_params()
    cfg = params.get("explain", {"sample_size": 2000, "top_k": 10})
    model = joblib.load(MODELS_DIR / "champion.joblib")
    meta = read_json(MODELS_DIR / "champion_meta.json")

    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    X, y = make_xy(valid, params)
    # Keep every fraud plus a random sample of legitimate rows so frauds are visible.
    rng = np.random.default_rng(params["project"]["seed"])
    legit_idx = rng.choice(np.where(y == 0)[0], size=min(cfg["sample_size"], int((y == 0).sum())), replace=False)
    idx = np.concatenate([np.where(y == 1)[0], legit_idx])
    Xs = X.iloc[idx]

    sv = shap_values(model, Xs, X.iloc[legit_idx[:500]])
    vals = sv.values if sv.values.ndim == 2 else sv.values[..., 1]
    importance = pd.Series(np.abs(vals).mean(axis=0), index=X.columns).sort_values(ascending=False)
    top = importance.head(cfg["top_k"])

    plt.figure()
    shap.summary_plot(vals, Xs, max_display=cfg["top_k"], show=False)
    plt.title(f"SHAP summary – {meta['model_family']} v{meta['version']}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150)
    plt.close("all")

    prob = model.predict_proba(Xs)[:, 1]
    i = int(np.argmax(prob))
    plt.figure()
    shap.plots.waterfall(sv[i] if sv.values.ndim == 2 else sv[i, :, 1], max_display=10, show=False)
    plt.title(f"Why this transaction was flagged (score {prob[i]:.3f})", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_local_top_alert.png", dpi=150)
    plt.close("all")

    out = {"model": meta["model_family"], "version": meta["version"],
           "sample_rows": int(len(Xs)), "frauds_in_sample": int((y.iloc[idx] == 1).sum()),
           "top_features": [{"feature": f, "mean_abs_shap": float(v)} for f, v in top.items()]}
    write_json(TRAINING_REPORTS_DIR / "explainability.json", out)

    setup_mlflow(params)
    with mlflow.start_run(run_id=meta["run_id"]):
        mlflow.log_artifact(str(FIGURES_DIR / "shap_summary.png"), "explainability")
        mlflow.log_artifact(str(FIGURES_DIR / "shap_local_top_alert.png"), "explainability")
        mlflow.log_artifact(str(TRAINING_REPORTS_DIR / "explainability.json"), "explainability")
    print("Top features:", ", ".join(top.index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
