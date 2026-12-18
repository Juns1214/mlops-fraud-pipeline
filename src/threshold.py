"""Operating-threshold selection (requirement 4).

The threshold that minimises expected business cost on the validation set is
chosen, subject to a minimum recall so that the model never trades away
fraud detection purely to save review effort.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import classification_metrics


def threshold_table(y, prob, amount, review_cost: float, step: float = 0.01) -> pd.DataFrame:
    grid = np.round(np.arange(step, 1.0, step), 4)
    rows = [classification_metrics(y, prob, t, amount, review_cost) for t in grid]
    return pd.DataFrame(rows)[[
        "threshold", "precision", "recall", "f1", "fpr", "alerts",
        "tp", "fp", "fn", "missed_fraud_amount", "review_cost", "total_cost",
    ]]


def select_threshold(table: pd.DataFrame, min_recall: float) -> dict:
    """Lowest-cost threshold whose recall >= min_recall.

    Falls back to the highest-recall threshold if none meets the floor.
    Ties on cost are broken towards the higher threshold (fewer alerts).
    """
    ok = table[table["recall"] >= min_recall]
    if ok.empty:
        best = table.sort_values(["recall", "threshold"], ascending=[False, False]).iloc[0]
        rule = "fallback_max_recall"
    else:
        best = ok.sort_values(["total_cost", "threshold"], ascending=[True, False]).iloc[0]
        rule = "min_cost_with_recall_floor"
    f1_best = table.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
    return {
        "threshold": float(best["threshold"]),
        "rule": rule,
        "min_recall": float(min_recall),
        "validation_cost": float(best["total_cost"]),
        "validation_recall": float(best["recall"]),
        "validation_precision": float(best["precision"]),
        "best_f1_threshold": float(f1_best["threshold"]),
    }
