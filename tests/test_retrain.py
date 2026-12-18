"""Promotion-gate and data-window tests for retraining."""
import pandas as pd

from src.retrain import gate, history_for, split_recent


def test_gate_passes_when_challenger_better(params):
    g = gate({"pr_auc": 0.2}, {"pr_auc": 0.8}, 0.80, 0.81, params)
    assert g["passed"]


def test_gate_blocks_worse_holdout(params):
    g = gate({"pr_auc": 0.8}, {"pr_auc": 0.7}, 0.80, 0.81, params)
    assert not g["passed"] and not g["checks"]["holdout_pr_auc_not_worse"]


def test_gate_blocks_forgetting_old_patterns(params):
    g = gate({"pr_auc": 0.2}, {"pr_auc": 0.9}, 0.80, 0.60, params)
    assert not g["passed"] and not g["checks"]["validation_no_large_regression"]


def test_holdout_is_the_newest_part():
    df = pd.DataFrame({"Time": range(100), "x": range(100)}).sample(frac=1, random_state=0)
    older, newer = split_recent(df, 0.5)
    assert older["Time"].max() < newer["Time"].min() and len(newer) == 50


def test_history_only_uses_earlier_batches(params):
    assert history_for("prod_3", params) == ["prod_1", "prod_2"]
    assert history_for("prod_1", params) == []
    assert history_for("scn_covariate_shift", params) == []  # scenarios are copies of prod_1
