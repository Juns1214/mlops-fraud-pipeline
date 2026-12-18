"""The trigger fires exactly in the four situations the brief describes."""
from src.trigger import evaluate

BASE = 0.80


def obs(**kw):
    o = {"validation_passed": True, "drift_share": 0.10, "key_feature_psi": {"log_amount": 0.02},
         "prediction_psi": 0.05, "labels_available": True, "frauds": 25, "pr_auc": 0.80, "recall": 0.85}
    o.update(kw)
    return o


def test_normal_batch_no_trigger(params):
    d = evaluate(obs(), BASE, params)
    assert d["status"] == "OK" and not d["retrain_candidate"]


def test_shifted_amount_gives_warning(params):
    d = evaluate(obs(key_feature_psi={"log_amount": 1.5}), BASE, params)
    assert d["status"] == "DRIFT_WARNING" and "KEY_FEATURE_DRIFT" in d["reason_codes"]


def test_lower_recall_gives_performance_trigger(params):
    d = evaluate(obs(recall=0.40), BASE, params)
    assert d["status"] == "PERFORMANCE_ALERT" and "RECALL_BELOW_FLOOR" in d["reason_codes"]
    assert d["retrain_candidate"]


def test_pr_auc_drop_gives_performance_trigger(params):
    d = evaluate(obs(pr_auc=0.50), BASE, params)
    assert "PR_AUC_DROP" in d["reason_codes"]


def test_many_shifted_features_gives_retrain(params):
    d = evaluate(obs(drift_share=0.62), BASE, params)
    assert d["status"] == "RETRAIN" and d["retrain_candidate"]


def test_moderate_drift_is_only_a_warning(params):
    assert evaluate(obs(drift_share=0.35), BASE, params)["status"] == "DRIFT_WARNING"


def test_failed_validation_quarantines(params):
    assert evaluate(obs(validation_passed=False), BASE, params)["status"] == "QUARANTINE"


def test_too_few_frauds_skips_performance_rules(params):
    d = evaluate(obs(frauds=3, recall=0.0, pr_auc=0.0), BASE, params)
    assert d["status"] == "OK" and "TOO_FEW_LABELLED_FRAUDS" in d["reason_codes"]


def test_pending_labels_skip_performance_rules(params):
    d = evaluate(obs(labels_available=False, recall=0.0), BASE, params)
    assert d["status"] == "OK" and "LABELS_PENDING" in d["reason_codes"]


def test_retrain_outranks_performance(params):
    d = evaluate(obs(drift_share=0.7, recall=0.2), BASE, params)
    assert d["status"] == "RETRAIN"
    assert {"FEATURE_DRIFT_RETRAIN", "RECALL_BELOW_FLOOR"} <= set(d["reason_codes"])
