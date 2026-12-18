"""Training tests: models build, learn a signal, and champion selection follows the rule."""
from src.features import make_xy
from src.metrics import classification_metrics
from src.models import build_model, predict_proba
from src.train import select_champion


def _fake(name, cost, pr_auc):
    return {"name": name, "val_op": {"total_cost": cost}, "val_default": {"pr_auc": pr_auc}}


def test_champion_is_lowest_cost():
    rs = [_fake("a", 100, 0.9), _fake("b", 50, 0.7), _fake("c", 80, 0.95)]
    assert select_champion(rs, "total_cost")["name"] == "b"


def test_champion_by_pr_auc():
    rs = [_fake("a", 100, 0.9), _fake("b", 50, 0.7)]
    assert select_champion(rs, "pr_auc")["name"] == "a"


def test_every_model_learns_the_toy_signal(toy_df, params):
    X, y = make_xy(toy_df, params)
    for name in params["train"]["models"]:
        cfg = dict(params["train"][name])
        if "n_estimators" in cfg:
            cfg["n_estimators"] = 30
        model = build_model(name, cfg, seed=0)
        model.fit(X, y)
        m = classification_metrics(y, predict_proba(model, X), 0.5)
        assert m["roc_auc"] > 0.9, name


def test_training_is_reproducible(toy_df, params):
    X, y = make_xy(toy_df, params)
    cfg = dict(params["train"]["xgboost"], n_estimators=20)
    p1 = predict_proba(build_model("xgboost", cfg, 7).fit(X, y), X)
    p2 = predict_proba(build_model("xgboost", cfg, 7).fit(X, y), X)
    assert (p1 == p2).all()
