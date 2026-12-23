"""Data-validation tests: good data passes, each kind of defect is caught."""
import numpy as np

from src.validate import validate_frame


def test_clean_data_passes(toy_df, params):
    assert validate_frame(toy_df, params)["passed"]


def test_missing_column_fails(toy_df, params):
    report = validate_frame(toy_df.drop(columns=["V3"]), params)
    assert not report["passed"] and not report["schema_passed"]


def test_null_values_fail(toy_df, params):
    bad = toy_df.copy()
    bad.loc[5:9, "Amount"] = np.nan
    assert not validate_frame(bad, params)["schema_passed"]


def test_negative_amount_fails(toy_df, params):
    bad = toy_df.copy()
    bad.loc[0, "Amount"] = -10
    assert not validate_frame(bad, params)["schema_passed"]


def test_out_of_range_pca_value_fails(toy_df, params):
    bad = toy_df.copy()
    bad.loc[0, "V7"] = 1e6
    assert not validate_frame(bad, params)["schema_passed"]


def test_unexpected_label_fails(toy_df, params):
    bad = toy_df.copy()
    bad.loc[0, "Class"] = 2
    assert not validate_frame(bad, params)["schema_passed"]


def test_wrong_dtype_fails(toy_df, params):
    bad = toy_df.astype({"V1": object})
    bad.loc[0, "V1"] = "abc"
    assert not validate_frame(bad, params)["schema_passed"]


def test_unexpected_extra_column_fails(toy_df, params):
    bad = toy_df.assign(card_number="x")
    assert not validate_frame(bad, params)["schema_passed"]


def test_fraud_rate_out_of_range_fails(toy_df, params):
    bad = toy_df.copy()
    bad["Class"] = 1
    report = validate_frame(bad, params)
    rate = next(c for c in report["dataset_checks"] if c["check"] == "fraud_rate")
    assert not rate["passed"]


def test_unlabelled_batch_can_pass(toy_df, params):
    assert validate_frame(toy_df.drop(columns=["Class"]), params, require_label=False)["passed"]

