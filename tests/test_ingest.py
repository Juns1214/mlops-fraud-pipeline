"""Ingestion tests: the split is time-ordered, disjoint and loses no rows."""
from src.features import add_features, feature_columns
from src.ingest import time_split


def test_split_keeps_every_row(toy_df, params):
    parts = time_split(toy_df, params)
    assert sum(len(p) for p in parts.values()) == len(toy_df)


def test_split_is_time_ordered(toy_df, params):
    parts = list(time_split(toy_df.sample(frac=1, random_state=1), params).values())
    for earlier, later in zip(parts, parts[1:]):
        assert earlier["Time"].max() <= later["Time"].min()


def test_expected_split_names(toy_df, params):
    names = list(time_split(toy_df, params))
    assert names[:2] == ["train", "valid"]
    assert len(names) == 2 + params["data"]["n_prod_batches"]


def test_features_do_not_use_raw_time(params):
    assert "Time" not in feature_columns(params)


def test_engineered_features(toy_df):
    out = add_features(toy_df)
    assert out["hour"].between(0, 23).all()
    assert (out["log_amount"] >= 0).all()
