"""Metric and threshold tests with hand-checkable numbers."""
import numpy as np
import pandas as pd

from src.metrics import business_cost, classification_metrics
from src.threshold import select_threshold, threshold_table

Y = np.array([0, 0, 0, 0, 1, 1])
P = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.4])
AMT = np.array([10, 10, 10, 10, 100, 50])


def test_confusion_counts_at_threshold():
    m = classification_metrics(Y, P, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 3)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_accuracy_is_not_reported():
    assert "accuracy" not in classification_metrics(Y, P, 0.5)


def test_business_cost():
    c = business_cost(Y, (P >= 0.5).astype(int), AMT, review_cost=5)
    assert c["missed_fraud_amount"] == 50  # the 0.4 fraud is missed
    assert c["review_cost"] == 10          # two alerts
    assert c["total_cost"] == 60


def test_single_class_batch_has_no_auc():
    m = classification_metrics(np.zeros(5), np.linspace(0, 1, 5), 0.5)
    assert m["pr_auc"] is None and m["roc_auc"] is None


def test_lower_threshold_never_reduces_recall():
    t = threshold_table(Y, P, AMT, 5, step=0.05)
    assert t["recall"].is_monotonic_decreasing


def test_threshold_respects_recall_floor():
    t = threshold_table(Y, P, AMT, 5, step=0.05)
    chosen = select_threshold(t, min_recall=1.0)
    assert chosen["validation_recall"] == 1.0 and chosen["threshold"] <= 0.4


def test_threshold_fallback_when_floor_impossible():
    t = pd.DataFrame({"threshold": [0.2, 0.5], "recall": [0.5, 0.4], "precision": [0.1, 0.2],
                      "f1": [0.2, 0.3], "total_cost": [10, 5]})
    assert select_threshold(t, 0.9)["rule"] == "fallback_max_recall"


def test_bootstrap_interval_contains_point_estimate():
    from sklearn.metrics import average_precision_score
    from src.metrics import bootstrap_pr_auc_ci
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.02).astype(int)
    p = np.clip(y * 0.6 + rng.random(3000) * 0.5, 0, 1)
    lo, hi = bootstrap_pr_auc_ci(y, p, n_boot=200)
    assert lo <= average_precision_score(y, p) <= hi
