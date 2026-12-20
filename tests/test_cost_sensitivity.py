"""Cost-sensitivity tests: one row per cost, and a dearer alert never lowers the threshold."""
from src.cost_sensitivity import sensitivity_table
from src.features import make_xy
from src.models import build_model, predict_proba
from src.threshold import select_threshold, threshold_table


def _scores(toy_df, params):
    X, y = make_xy(toy_df, params)
    model = build_model("logistic_regression", params["train"]["logistic_regression"], seed=0)
    model.fit(X, y)
    return y, predict_proba(model, X), toy_df["Amount"]


def test_one_row_per_cost_and_matches_training_rule(toy_df, params):
    y, prob, amt = _scores(toy_df, params)
    rows = sensitivity_table(y, prob, amt, [1.0, 2.5, 5.0], 0.7, 0.01, 0.5)
    assert [r["review_cost_eur"] for r in rows] == [1.0, 2.5, 5.0]
    direct = select_threshold(threshold_table(y, prob, amt, 5.0, 0.01), 0.7)
    assert rows[-1]["threshold"] == direct["threshold"]
    assert all(r["extra_cost_of_keeping_deployed_eur"] >= -1e-9 for r in rows)


def test_higher_review_cost_never_lowers_threshold(toy_df, params):
    y, prob, amt = _scores(toy_df, params)
    rows = sensitivity_table(y, prob, amt, [1.0, 2.5, 5.0, 20.0], 0.0, 0.01, 0.5)
    ths = [r["threshold"] for r in rows]
    assert ths == sorted(ths)
