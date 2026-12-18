"""Drift statistics: Population Stability Index (PSI) and Kolmogorov-Smirnov.

PSI is the decision statistic. KS p-values are reported for reference only:
with ~25,000 rows per batch, KS flags differences far too small to matter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-6


def psi(reference, current, bins: int = 10) -> float:
    """PSI with quantile bins taken from the reference distribution."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant reference
        edges = np.array([-np.inf, np.median(ref), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str],
                  bins: int = 10, psi_threshold: float = 0.2) -> pd.DataFrame:
    rows = []
    for f in features:
        ks = ks_2samp(ref[f], cur[f])
        p = psi(ref[f], cur[f], bins)
        rows.append({"feature": f, "psi": p, "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "drifted": p > psi_threshold})
    return pd.DataFrame(rows)
