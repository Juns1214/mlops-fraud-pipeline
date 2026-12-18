"""MLflow helpers (requirement 7: model versions, parameters, metrics, artefacts)."""
from __future__ import annotations

import subprocess

import mlflow

from src.config import ROOT


def setup_mlflow(params: dict) -> None:
    uri = params["project"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + str((ROOT / uri.replace("sqlite:///", "")).as_posix())
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(params["project"]["experiment_name"])


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def flat(prefix: str, metrics: dict) -> dict:
    """MLflow metrics must be numbers; drop None/strings and add a prefix."""
    return {f"{prefix}_{k}": float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and v is not None and k != "n"}
