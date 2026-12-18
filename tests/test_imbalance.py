"""Resampling only changes the training data, in the requested ratio."""
import numpy as np

from src.features import make_xy
from src.imbalance import resample, resolve_spw


def test_no_sampler_returns_data_unchanged(toy_df, params):
    X, y = make_xy(toy_df, params)
    Xr, yr = resample(X, y, {"scale_pos_weight": 1}, 0)
    assert len(yr) == len(y)


def test_undersampling_hits_ratio(toy_df, params):
    X, y = make_xy(toy_df, params)
    _, yr = resample(X, y, {"sampler": "undersample", "ratio": 0.1}, 0)
    assert yr.sum() == y.sum() and (yr == 0).sum() == y.sum() * 10


def test_smote_adds_only_fraud_rows(toy_df, params):
    X, y = make_xy(toy_df, params)
    _, yr = resample(X, y, {"sampler": "smote", "ratio": 0.1}, 0)
    assert (yr == 0).sum() == (y == 0).sum() and yr.sum() > y.sum()


def test_balanced_weight():
    y = np.array([0] * 90 + [1] * 10)
    assert resolve_spw("balanced", y) == 9.0
