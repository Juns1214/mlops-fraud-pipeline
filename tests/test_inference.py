"""Batch inference produces one decision per row and respects the threshold."""
from src.features import make_xy
from src.inference import score_batch
from src.models import build_model


def _model(toy_df, params):
    X, y = make_xy(toy_df, params)
    return build_model("random_forest", dict(params["train"]["random_forest"], n_estimators=20), 0).fit(X, y)


def test_one_decision_per_row(toy_df, params):
    out = score_batch(toy_df, _model(toy_df, params), 0.5, params)
    assert len(out) == len(toy_df)
    assert set(out["decision"]) <= {"REVIEW", "APPROVE"}
    assert out["fraud_score"].between(0, 1).all()


def test_threshold_controls_alerts(toy_df, params):
    m = _model(toy_df, params)
    low = (score_batch(toy_df, m, 0.05, params)["decision"] == "REVIEW").sum()
    high = (score_batch(toy_df, m, 0.95, params)["decision"] == "REVIEW").sum()
    assert low >= high


def test_unlabelled_batch_can_be_scored(toy_df, params):
    out = score_batch(toy_df.drop(columns=["Class"]), _model(toy_df, params), 0.5, params)
    assert "Class" not in out.columns
