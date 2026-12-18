"""Drift statistics behave as expected on controlled data."""
import numpy as np
import pandas as pd

from src.drift import feature_drift, psi


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-3


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(1, 1, 5000)) > 0.2


def test_psi_same_distribution_small():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=20000), rng.normal(size=20000)) < 0.05


def test_feature_drift_flags_only_shifted_column():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    cur = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(2, 1, 3000)})
    d = feature_drift(ref, cur, ["a", "b"]).set_index("feature")
    assert not d.loc["a", "drifted"] and d.loc["b", "drifted"]
