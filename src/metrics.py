"""Imbalance-aware metrics (requirement 3) and business cost (requirement 4).

Accuracy is deliberately not reported: predicting "legitimate" for every
transaction would already score about 99.8%.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def business_cost(y_true, y_pred, amount, review_cost: float) -> dict:
    """Missed fraud loses its Amount; every alert costs a review fee."""
    y_true, y_pred, amount = map(np.asarray, (y_true, y_pred, amount))
    missed = (y_true == 1) & (y_pred == 0)
    missed_amount = float(amount[missed].sum())
    review = float(y_pred.sum() * review_cost)
    return {
        "missed_fraud_amount": round(missed_amount, 2),
        "review_cost": round(review, 2),
        "total_cost": round(missed_amount + review, 2),
    }


def classification_metrics(y_true, prob, threshold: float, amount=None, review_cost: float = 0.0) -> dict:
    """Threshold-free (PR-AUC, ROC-AUC) and threshold-dependent metrics."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    both_classes = len(np.unique(y_true)) == 2
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    out = {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "frauds": int(y_true.sum()),
        "pr_auc": float(average_precision_score(y_true, prob)) if both_classes else None,
        "roc_auc": float(roc_auc_score(y_true, prob)) if both_classes else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "alerts": int(tp + fp),
    }
    if amount is not None:
        out.update(business_cost(y_true, y_pred, amount, review_cost))
    return out


def bootstrap_pr_auc_ci(y_true, prob, n_boot: int = 300, alpha: float = 0.10, seed: int = 0):
    """Percentile bootstrap interval for PR-AUC.

    With only 20-40 frauds per batch, PR-AUC is noisy; the interval shows how
    much a single batch's value can move by chance.
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_true[idx], prob[idx]))
    if not vals:
        return None, None
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
