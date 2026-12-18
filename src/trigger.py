"""Retraining / review trigger (requirement 8).

Pure decision logic, kept separate from data handling so it can be unit
tested directly. Inputs are the monitoring observations for one batch;
output is a status, the reason codes behind it and the action to take.

Status (most severe first):
  QUARANTINE         batch failed data validation; not scored
  RETRAIN            > drift_retrain_share of monitored features drifted
  PERFORMANCE_ALERT  labelled performance fell (PR-AUC drop or recall floor)
  DRIFT_WARNING      moderate drift, key-feature drift or prediction drift
  OK                 all signals within thresholds
"""
from __future__ import annotations

SEVERITY = {"OK": 0, "DRIFT_WARNING": 1, "PERFORMANCE_ALERT": 2, "RETRAIN": 3, "QUARANTINE": 4}

ACTIONS = {
    "OK": "Continue serving the champion.",
    "DRIFT_WARNING": "Continue serving; notify the ML team and watch the next batch closely.",
    "PERFORMANCE_ALERT": "Model review: train a challenger on recent labelled data; a person decides on promotion.",
    "RETRAIN": "Train a challenger on recent labelled data; promote only if it passes the gate and is approved.",
    "QUARANTINE": "Batch blocked before inference; return to data engineering for correction.",
}


def evaluate(obs: dict, baseline_pr_auc: float, params: dict) -> dict:
    t = params["trigger"]
    m = params["monitoring"]
    codes, reasons = [], []

    if not obs.get("validation_passed", True):
        return _decision("QUARANTINE", ["DATA_VALIDATION_FAILED"],
                         [f"data validation failed: {obs.get('validation_summary', 'see report')}"])

    status = "OK"
    share = obs["drift_share"]
    if share > t["drift_retrain_share"]:
        status = "RETRAIN"
        codes.append("FEATURE_DRIFT_RETRAIN")
        reasons.append(f"{share:.0%} of monitored features drifted (> {t['drift_retrain_share']:.0%})")
    elif share >= t["drift_warning_share"]:
        status = _worse(status, "DRIFT_WARNING")
        codes.append("FEATURE_DRIFT_WARNING")
        reasons.append(f"{share:.0%} of monitored features drifted (>= {t['drift_warning_share']:.0%})")

    for feat, value in obs.get("key_feature_psi", {}).items():
        if value > m["psi_drift"]:
            status = _worse(status, "DRIFT_WARNING")
            codes.append("KEY_FEATURE_DRIFT")
            reasons.append(f"key feature {feat} PSI {value:.2f} > {m['psi_drift']}")

    pred_psi = obs.get("prediction_psi")
    if pred_psi is not None and pred_psi > t["prediction_psi_warning"]:
        status = _worse(status, "DRIFT_WARNING")
        codes.append("PREDICTION_DRIFT")
        reasons.append(f"score distribution PSI {pred_psi:.2f} > {t['prediction_psi_warning']}")

    frauds = obs.get("frauds")
    if not obs.get("labels_available", False):
        codes.append("LABELS_PENDING")
        reasons.append("labels not yet available; performance rules not evaluated")
    elif frauds is None or frauds < m["min_frauds_for_performance"]:
        codes.append("TOO_FEW_LABELLED_FRAUDS")
        reasons.append(f"{frauds} labelled frauds < {m['min_frauds_for_performance']}; performance rules not evaluated")
    else:
        drop = 100 * (baseline_pr_auc - obs["pr_auc"]) / baseline_pr_auc
        if drop > t["pr_auc_drop_pct"]:
            status = _worse(status, "PERFORMANCE_ALERT")
            codes.append("PR_AUC_DROP")
            reasons.append(f"PR-AUC {obs['pr_auc']:.3f} is {drop:.0f}% below baseline {baseline_pr_auc:.3f} (> {t['pr_auc_drop_pct']}%)")
        if obs["recall"] < t["recall_floor"]:
            status = _worse(status, "PERFORMANCE_ALERT")
            codes.append("RECALL_BELOW_FLOOR")
            reasons.append(f"recall {obs['recall']:.2f} < floor {t['recall_floor']}")

    if status == "OK" and not [c for c in codes if c not in ("LABELS_PENDING", "TOO_FEW_LABELLED_FRAUDS")]:
        codes.insert(0, "WITHIN_THRESHOLDS")
        reasons.insert(0, "all evaluated signals within thresholds")
    return _decision(status, codes, reasons)


def _worse(a: str, b: str) -> str:
    return a if SEVERITY[a] >= SEVERITY[b] else b


def _decision(status, codes, reasons):
    return {"status": status, "reason_codes": codes, "reasons": reasons, "action": ACTIONS[status],
            "retrain_candidate": status in ("RETRAIN", "PERFORMANCE_ALERT")}
