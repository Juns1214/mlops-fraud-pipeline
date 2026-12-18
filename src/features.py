"""Feature processing shared by training, inference and monitoring.

Keeping this in one function guarantees that training and production batches
are transformed identically (no training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with engineered features added.

    * log_amount: Amount is heavily right-skewed; log1p stabilises it.
    * hour: hour of day derived from Time. Raw Time (seconds since the first
      transaction in the file) is not meaningful for future batches.
    """
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    out["hour"] = ((out["Time"] // 3600) % 24).astype(int)
    return out


def feature_columns(params: dict) -> list[str]:
    f = params["features"]
    return [*f["pca_features"], *f["engineered"]]


def make_xy(df: pd.DataFrame, params: dict):
    """Model matrix X and (if present) target y."""
    data = add_features(df)
    X = data[feature_columns(params)]
    y = data["Class"].astype(int) if "Class" in data.columns else None
    return X, y
