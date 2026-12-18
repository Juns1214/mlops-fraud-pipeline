"""Small synthetic data with the real schema, so tests run in seconds
without the 150 MB Kaggle file."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_params


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture()
def toy_df():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_000, n)))
    df["Amount"] = rng.gamma(2.0, 40.0, n).round(2)
    df["Class"] = 0
    fraud_idx = rng.choice(n, 20, replace=False)
    df.loc[fraud_idx, "Class"] = 1
    df.loc[fraud_idx, "V14"] -= 4  # give fraud a learnable signal
    return df
