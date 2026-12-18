"""Monitoring stage (requirements 1, 2, 6, 8).

For every incoming batch (natural production slices and simulated scenarios):
  1. validate        -> failed batches are quarantined, not scored
  2. batch inference -> scores + REVIEW/APPROVE decisions saved
  3. drift           -> feature (PSI/KS), key-feature, prediction and target drift
  4. performance     -> metrics and business cost when labels are available
  5. trigger         -> OK / DRIFT_WARNING / PERFORMANCE_ALERT / RETRAIN / QUARANTINE
  6. evidence        -> Evidently HTML report, JSON summary, Markdown decision log, figures
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import BATCH_DIR, DATA_DIR, SCENARIO_DIR, FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, load_params, read_json, write_json  # noqa: E402
from src.drift import feature_drift, psi  # noqa: E402
from src.features import add_features, make_xy  # noqa: E402
from src.inference import load_model, score_batch  # noqa: E402
from src.metrics import bootstrap_pr_auc_ci, classification_metrics  # noqa: E402
from src.models import predict_proba  # noqa: E402
from src.simulate_batches import EXPECTED  # noqa: E402
from src.tracking import setup_mlflow  # noqa: E402
from src.trigger import evaluate  # noqa: E402
from src.validate import validate_frame  # noqa: E402

MON_DIR = REPORTS_DIR / "monitoring"
NATURAL = ["prod_1", "prod_2", "prod_3", "prod_4"]
SCENARIOS = list(EXPECTED)


def monitored_features(params):
    excl = set(params["monitoring"]["exclude_from_drift"])
    return [f for f in [*params["features"]["pca_features"], *params["features"]["engineered"]] if f not in excl]


def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, path, seed: int) -> bool:
    """Rich HTML drift report as human-readable evidence (best effort)."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        r = ref.sample(min(5000, len(ref)), random_state=seed)
        c = cur.sample(min(5000, len(cur)), random_state=seed)
        Report([DataDriftPreset()]).run(c, r).save_html(str(path))
        return True
    except Exception as exc:  # never let the HTML report break monitoring
        print(f"  Evidently report skipped: {exc.__class__.__name__}: {exc}")
        return False


def monitor_batch(name, df, ref_feat, ref_scores, model, threshold, baseline, params, version):
    m = params["monitoring"]
    feats = monitored_features(params)
    rec = {"batch": name, "kind": "simulated" if name.startswith("scn_") else "natural",
           "rows": len(df), "model_version": version, "threshold": threshold}

    val = validate_frame(df, params, require_label=False, name=name)
    rec["validation_passed"] = val["passed"]
    if not val["passed"]:
        rec["validation_summary"] = val["schema_errors"] or [c for c in val["dataset_checks"] if not c["passed"]]
        rec["decision"] = evaluate({"validation_passed": False,
                                    "validation_summary": f"{len(val['schema_errors'])} schema error group(s)"},
                                   baseline["pr_auc"], params)
        return rec, None

    scored = score_batch(df, model, threshold, params)
    (DATA_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    scored.to_parquet(DATA_DIR / "predictions" / f"{name}.parquet")

    cur_feat = add_features(df)
    fd = feature_drift(ref_feat, cur_feat, feats, m["psi_bins"], m["psi_drift"])
    fd.to_csv(MON_DIR / "drift_tables" / f"{name}.csv", index=False)
    rec["drift_share"] = float(fd["drifted"].mean())
    rec["drifted_features"] = fd.loc[fd["drifted"], "feature"].tolist()
    rec["key_feature_psi"] = {k: float(fd.set_index("feature").loc[k, "psi"]) for k in m["key_features"]}
    rec["prediction_psi"] = psi(ref_scores, scored["fraud_score"], m["psi_bins"])
    rec["alert_rate"] = float((scored["decision"] == "REVIEW").mean())
    rec["mean_score"] = float(scored["fraud_score"].mean())

    if "Class" in df.columns:
        rec["labels_available"] = True
        rec["fraud_rate"] = float(df["Class"].mean())
        rec["fraud_rate_ratio_to_reference"] = rec["fraud_rate"] / baseline["fraud_rate"]
        perf = classification_metrics(df["Class"], scored["fraud_score"], threshold, df["Amount"],
                                      params["threshold"]["review_cost"])
        rec.update({k: perf[k] for k in ("frauds", "pr_auc", "roc_auc", "precision", "recall", "f1",
                                          "fpr", "fnr", "tp", "fp", "fn", "alerts",
                                          "missed_fraud_amount", "review_cost", "total_cost")})
        rec["cost_per_1000_tx"] = 1000 * perf["total_cost"] / len(df)
        lo, hi = bootstrap_pr_auc_ci(df["Class"], scored["fraud_score"], seed=params["project"]["seed"])
        rec["pr_auc_ci90"] = [lo, hi]
    else:
        rec["labels_available"] = False

    rec["decision"] = evaluate(rec, baseline["pr_auc"], params)
    html = MON_DIR / "evidently" / f"{name}.html"
    rec["evidently_html"] = html.relative_to(REPORTS_DIR.parent).as_posix() if evidently_report(
        ref_feat[feats], cur_feat[feats], html, params["project"]["seed"]) else None
    return rec, fd


def drift_calibration(train_feat, ref_feat, natural: dict, params) -> dict:
    """Natural drift levels used to justify the trigger thresholds."""
    feats = monitored_features(params)
    m = params["monitoring"]
    share = lambda r, c: float(feature_drift(r, c, feats, m["psi_bins"], m["psi_drift"])["drifted"].mean())  # noqa: E731
    halves = np.array_split(np.arange(len(ref_feat)), 2)
    return {
        "note": "Share of monitored features with PSI > psi_drift under normal conditions.",
        "valid_halves_vs_train": [share(train_feat, ref_feat.iloc[h]) for h in halves],
        "natural_batches_vs_train": {k: share(train_feat, v) for k, v in natural.items()},
        "natural_batches_vs_valid_reference": {k: share(ref_feat, v) for k, v in natural.items()},
        "chosen_thresholds": {"warning": params["trigger"]["drift_warning_share"],
                              "retrain": params["trigger"]["drift_retrain_share"]},
    }


def write_log(records, baseline, params):
    t = params["trigger"]
    lines = [
        "# Monitoring and retraining-trigger log", "",
        f"Champion: **{baseline['model']} v{baseline['version']}**, operating threshold "
        f"**{baseline['threshold']:.2f}**, validation PR-AUC baseline **{baseline['pr_auc']:.3f}**.", "",
        f"Rules: retrain if > {t['drift_retrain_share']:.0%} of monitored features drift (PSI > "
        f"{params['monitoring']['psi_drift']}); warning if >= {t['drift_warning_share']:.0%}, if a key feature "
        f"drifts, or if score PSI > {t['prediction_psi_warning']}; performance alert if PR-AUC drops > "
        f"{t['pr_auc_drop_pct']}% or recall < {t['recall_floor']} (only with >= "
        f"{params['monitoring']['min_frauds_for_performance']} labelled frauds).", "",
        f"Target drift (fraud rate vs the reference {100 * baseline['fraud_rate']:.3f}%) and cost per 1,000 transactions "
        "are reported for every batch but do not trigger on their own: with 20-45 frauds per batch the rate "
        "moves a lot by chance, and a change in fraud rate alone does not mean the model is failing.", "",
        "| Batch | Type | Expected | Status | Drifted features | log_amount PSI | Score PSI | Frauds | Fraud rate (x ref) | PR-AUC (90% CI) | Recall | Precision | Cost (EUR) | Cost / 1k tx | Reasons |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    def rate(r):
        if r.get("fraud_rate") is None:
            return "n/a"
        return f"{100 * r['fraud_rate']:.3f}% ({r['fraud_rate_ratio_to_reference']:.2f}x)"

    def ci(r):
        c = r.get("pr_auc_ci90")
        return f" ({c[0]:.2f}-{c[1]:.2f})" if c and c[0] is not None else ""

    f = lambda v, p=3: "n/a" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))  # noqa: E731
    for r in records:
        d = r["decision"]
        lines.append(
            f"| {r['batch']} | {r['kind']} | {EXPECTED.get(r['batch'], '-')} | **{d['status']}** | "
            f"{f(r.get('drift_share'), 2) if r.get('drift_share') is None else format(r['drift_share'], '.0%')} | "
            f"{f(r.get('key_feature_psi', {}).get('log_amount'), 2)} | {f(r.get('prediction_psi'), 2)} | "
            f"{r.get('frauds', 'n/a')} | {rate(r)} | {f(r.get('pr_auc'))}{ci(r)} | {f(r.get('recall'), 2)} | {f(r.get('precision'), 2)} | "
            f"{f(r.get('total_cost'), 0)} | {f(r.get('cost_per_1000_tx'), 1)} | {'; '.join(d['reasons'])} |")
    lines += ["", "A RETRAIN or PERFORMANCE_ALERT status starts challenger training (`src/retrain.py`); "
              "the challenger replaces the champion only if it passes the promotion gate **and** a person approves "
              "(`python -m src.promote --approve`)."]
    (MON_DIR / "trigger_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def figures(records, drift_tables, ref_rate, ref_cost):
    nat = [r for r in records if "pr_auc" in r]
    # 1. performance across batches
    fig, ax = plt.subplots(figsize=(10, 4))
    names = [r["batch"] for r in nat]
    x = np.arange(len(names))
    for i, k in enumerate(["pr_auc", "recall", "precision"]):
        ax.bar(x + (i - 1) * 0.27, [r[k] for r in nat], 0.27, label=k)
    ax.set_xticks(x, names, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_title("Model performance per batch at the operating threshold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "monitoring_performance.png", dpi=150)
    plt.close(fig)
    # 1b. target and business-impact drift
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    a1.bar(names, [100 * r["fraud_rate"] for r in nat], color="#8172b2")
    a1.axhline(100 * ref_rate, ls="--", c="k", label=f"validation reference {100 * ref_rate:.3f}%")
    a1.set_title("Target drift: fraud rate per batch (%)")
    a1.legend(fontsize=8)
    a2.bar(names, [r["cost_per_1000_tx"] for r in nat], color="#c44e52")
    a2.axhline(ref_cost, ls="--", c="k", label=f"validation reference {ref_cost:.1f}")
    a2.set_title("Business impact: cost per 1,000 transactions (EUR)")
    a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "monitoring_target_and_cost.png", dpi=150)
    plt.close(fig)
    # 2. PSI heatmap
    mat = pd.DataFrame({b: t.set_index("feature")["psi"] for b, t in drift_tables.items()})
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(mat.clip(upper=1.0).values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=7)
    ax.set_title("Feature PSI vs validation reference (capped at 1.0; > 0.2 = drifted)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "monitoring_psi_heatmap.png", dpi=150)
    plt.close(fig)
    # 3. drift share per batch with thresholds
    fig, ax = plt.subplots(figsize=(9, 3.8))
    shares = {r["batch"]: r["drift_share"] for r in records if "drift_share" in r}
    colours = ["#d62728" if v > 0.5 else "#ff7f0e" if v >= 0.3 else "#2ca02c" for v in shares.values()]
    ax.bar(list(shares), list(shares.values()), color=colours)
    ax.axhline(0.3, ls="--", c="#ff7f0e", label="warning 30%")
    ax.axhline(0.5, ls="--", c="#d62728", label="retrain 50%")
    ax.set_ylabel("Share of features drifted")
    ax.set_title("Feature drift share per batch")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "monitoring_drift_share.png", dpi=150)
    plt.close(fig)


def main() -> int:
    params = load_params()
    for sub in ("drift_tables", "evidently"):
        (MON_DIR / sub).mkdir(parents=True, exist_ok=True)

    model, threshold, version = load_model(params, "champion")
    meta = read_json(REPORTS_DIR.parent / "models" / "champion_meta.json")
    baseline = {"model": meta["model_family"], "version": version, "threshold": threshold,
                "pr_auc": meta["validation_baseline"]["pr_auc"]}

    ref = pd.read_parquet(PROCESSED_DIR / f"{params['monitoring']['reference']}.parquet")
    ref_feat = add_features(ref)
    baseline["fraud_rate"] = float(ref["Class"].mean())
    X_ref, _ = make_xy(ref, params)
    ref_scores = predict_proba(model, X_ref)

    records, drift_tables = [], {}
    batches = {b: pd.read_parquet(BATCH_DIR / f"{b}.parquet") for b in NATURAL}
    batches.update({s: pd.read_parquet(SCENARIO_DIR / f"{s}.parquet") for s in SCENARIOS})
    for name, df in batches.items():
        rec, fd = monitor_batch(name, df, ref_feat, ref_scores, model, threshold, baseline, params, version)
        if fd is not None:
            drift_tables[name] = fd
        records.append(rec)
        exp = EXPECTED.get(name)
        flag = "" if exp is None else ("  (as expected)" if exp == rec["decision"]["status"] else f"  (EXPECTED {exp})")
        print(f"{name:<20} {rec['decision']['status']:<18}{flag}")

    write_json(MON_DIR / "monitoring_summary.json", {"baseline": baseline, "batches": records})
    write_json(MON_DIR / "trigger_decisions.json", [
        {"batch": r["batch"], "kind": r["kind"], "expected": EXPECTED.get(r["batch"]), **r["decision"]} for r in records])
    train_feat = add_features(pd.read_parquet(PROCESSED_DIR / "train.parquet"))
    write_json(MON_DIR / "drift_calibration.json",
               drift_calibration(train_feat, ref_feat, {b: add_features(batches[b]) for b in NATURAL}, params))
    write_log(records, baseline, params)
    vb = meta["validation_baseline"]
    figures(records, drift_tables, baseline["fraud_rate"], 1000 * vb["total_cost"] / vb["n"])

    setup_mlflow(params)
    with mlflow.start_run(run_name=f"monitoring_v{version}"):
        mlflow.set_tags({"stage": "monitoring", "model_version": version})
        for r in records:
            mlflow.log_metric(f"{r['batch']}_severity", {"OK": 0, "DRIFT_WARNING": 1, "PERFORMANCE_ALERT": 2,
                                                          "RETRAIN": 3, "QUARANTINE": 4}[r["decision"]["status"]])
            for k in ("drift_share", "prediction_psi", "pr_auc", "recall", "precision", "total_cost"):
                if r.get(k) is not None:
                    mlflow.log_metric(f"{r['batch']}_{k}", r[k])
        mlflow.log_artifact(str(MON_DIR / "trigger_log.md"))
        mlflow.log_artifact(str(MON_DIR / "monitoring_summary.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
