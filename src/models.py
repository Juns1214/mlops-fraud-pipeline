"""Model factory. No AutoML: each model and its hyperparameters are set
explicitly in params.yaml so every run is explainable and repeatable."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build_model(name: str, cfg: dict, seed: int):
    if name == "logistic_regression":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"],
                                       max_iter=cfg["max_iter"], random_state=seed)),
        ])
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"], criterion=cfg["criterion"],
            min_samples_leaf=cfg["min_samples_leaf"], class_weight=cfg["class_weight"],
            n_jobs=cfg["n_jobs"], random_state=seed,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"],
            max_depth=cfg["max_depth"], subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"], scale_pos_weight=cfg["scale_pos_weight"],
            eval_metric=cfg["eval_metric"], n_jobs=cfg["n_jobs"], random_state=seed,
            tree_method="hist",
        )
    raise ValueError(f"unknown model: {name}")


def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]
