"""Batch inference with the registered champion model.

The model is loaded from the MLflow Model Registry by alias
(`models:/nordlys-fraud-detector@champion`), so promoting a new version
changes what is served without touching this code. Every batch is validated
first; a batch that fails validation is not scored.

CLI:  python -m src.inference --input new_batch.csv --output scored.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import MODELS_DIR, load_params, read_json
from src.features import make_xy
from src.models import predict_proba
from src.tracking import setup_mlflow
from src.validate import validate_frame


def load_model(params: dict, alias: str = "champion"):
    """Return (model, threshold, version). Registry first, local file as fallback."""
    setup_mlflow(params)
    name = params["project"]["registered_model"]
    try:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(name, alias)
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        threshold = float(mv.tags["operating_threshold"])
        return model, threshold, int(mv.version)
    except Exception as exc:  # registry not available (e.g. fresh clone without mlflow.db)
        print(f"Registry load failed ({exc.__class__.__name__}); using models/{alias}.joblib")
        meta = read_json(MODELS_DIR / f"{alias}_meta.json")
        return joblib.load(MODELS_DIR / f"{alias}.joblib"), meta["operating_threshold"], meta["version"]


def score_batch(df: pd.DataFrame, model, threshold: float, params: dict) -> pd.DataFrame:
    X, _ = make_xy(df, params)
    out = pd.DataFrame(index=df.index)
    out["fraud_score"] = predict_proba(model, X)
    out["decision"] = (out["fraud_score"] >= threshold).map({True: "REVIEW", False: "APPROVE"})
    if "Class" in df.columns:
        out["Class"] = df["Class"].values
    out["Amount"] = df["Amount"].values
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score a batch of transactions with the champion model.")
    ap.add_argument("--input", required=True, help="CSV or parquet with the Kaggle columns (Class optional)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--alias", default="champion")
    args = ap.parse_args(argv)

    params = load_params()
    path = Path(args.input)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    report = validate_frame(df, params, require_label=False, name=path.stem)
    if not report["passed"]:
        print("Batch REJECTED by data validation:", report["schema_errors"] or report["dataset_checks"])
        return 2
    model, threshold, version = load_model(params, args.alias)
    scored = score_batch(df, model, threshold, params)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} rows with v{version} @ {threshold:.2f}: "
          f"{(scored['decision'] == 'REVIEW').sum()} sent for review")
    return 0


if __name__ == "__main__":
    sys.exit(main())
