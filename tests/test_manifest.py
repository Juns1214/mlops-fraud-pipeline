"""The run manifest reads pins correctly and flags version mismatches."""
from src.manifest import installed_versions, pinned_requirements


def test_every_requirement_is_pinned():
    pins = pinned_requirements()
    assert {"mlflow", "pandera", "dvc", "xgboost", "scikit-learn"} <= set(pins)


def test_mismatch_is_flagged():
    v = installed_versions({"pytest": "0.0.1", "not-a-real-package-xyz": "1.0"})
    assert v["pytest"]["match"] is False
    assert v["not-a-real-package-xyz"]["installed"] is None
