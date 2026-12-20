"""Sensitivity of the operating threshold to the assumed alert review cost.

The €5 review cost in params.yaml is an assumption for the fictional Nordlys Pay.
Bahnsen et al. (2013) use the same cost structure (missed fraud = transaction
amount, every alert = a fixed administrative cost) with €2.50 as their main value
and test €1–€5. This stage repeats that check on our validation slice:

  for each review cost: re-select the threshold with the same rule as training
  (lowest cost with recall >= min_recall) and compare it with simply keeping the
  deployed threshold.

The champion model itself is not re-selected, so the stage isolates the effect of
the cost assumption on the threshold. Output: reports/training/cost_sensitivity.{json,md}
and reports/figures/cost_sensitivity.png.
"""
from __future__ import annotations

import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, TRAINING_REPORTS_DIR, load_params, read_json, write_json  # noqa: E402
from src.features import make_xy  # noqa: E402
from src.metrics import classification_metrics  # noqa: E402
from src.models import predict_proba  # noqa: E402
from src.threshold import select_threshold, threshold_table  # noqa: E402


def sensitivity_table(y, prob, amount, review_costs, min_recall: float, step: float,
                      deployed_threshold: float) -> list[dict]:
    """One row per review cost: re-optimised threshold vs. keeping the deployed one."""
    rows = []
    for c in review_costs:
        table = threshold_table(y, prob, amount, float(c), step)
        op = select_threshold(table, min_recall)
        best = classification_metrics(y, prob, op["threshold"], amount, float(c))
        kept = classification_metrics(y, prob, deployed_threshold, amount, float(c))
        rows.append({
            "review_cost_eur": float(c),
            "threshold": op["threshold"],
            "rule": op["rule"],
            "recall": best["recall"],
            "precision": best["precision"],
            "alerts": int(best["alerts"]),
            "missed_fraud_eur": best["missed_fraud_amount"],
            "review_eur": best["review_cost"],
            "total_cost_eur": best["total_cost"],
            "total_cost_at_deployed_threshold_eur": kept["total_cost"],
            "extra_cost_of_keeping_deployed_eur": kept["total_cost"] - best["total_cost"],
        })
    return rows


def write_markdown(rows, deployed_threshold, path):
    lines = [
        "# Sensitivity of the threshold to the alert review cost (validation slice)", "",
        f"Deployed threshold: **{deployed_threshold:.2f}** (chosen at the configured review cost). "
        "Cost rule as in Bahnsen et al. (2013): missed fraud = transaction amount; "
        "every alert = fixed review cost.", "",
        "| Review cost (€) | Threshold | Recall | Precision | Alerts | Missed fraud (€) | Reviews (€) "
        "| Total (€) | Total if threshold kept (€) | Extra cost of keeping (€) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['review_cost_eur']:.2f} | {r['threshold']:.2f} | {r['recall']:.3f} | {r['precision']:.3f} "
            f"| {r['alerts']} | {r['missed_fraud_eur']:,.0f} | {r['review_eur']:,.0f} | {r['total_cost_eur']:,.0f} "
            f"| {r['total_cost_at_deployed_threshold_eur']:,.0f} | {r['extra_cost_of_keeping_deployed_eur']:,.0f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(rows, path):
    df = pd.DataFrame(rows)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(df["review_cost_eur"], df["total_cost_eur"], marker="o", label="Total cost, re-optimised threshold")
    ax1.plot(df["review_cost_eur"], df["total_cost_at_deployed_threshold_eur"], marker="s", linestyle="--",
             label="Total cost, deployed threshold kept")
    ax1.set_xlabel("Review cost per alert (€)")
    ax1.set_ylabel("Validation cost (€)")
    ax2 = ax1.twinx()
    ax2.plot(df["review_cost_eur"], df["threshold"], marker="^", color="grey", label="Chosen threshold")
    ax2.set_ylabel("Chosen threshold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax1.set_title("Threshold and cost under different review-cost assumptions")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    params = load_params()
    th = params["threshold"]
    meta = read_json(MODELS_DIR / "champion_meta.json")
    model = joblib.load(MODELS_DIR / "champion.joblib")
    deployed = float(meta["operating_threshold"])
    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    X, y = make_xy(valid, params)
    prob = predict_proba(model, X)
    rows = sensitivity_table(y, prob, valid["Amount"], params["cost_sensitivity"]["review_costs"],
                             th["min_recall"], th["grid_step"], deployed)
    write_json(TRAINING_REPORTS_DIR / "cost_sensitivity.json",
               {"model": meta.get("model_family"), "deployed_threshold": deployed,
                "configured_review_cost_eur": th["review_cost"], "rows": rows})
    write_markdown(rows, deployed, TRAINING_REPORTS_DIR / "cost_sensitivity.md")
    plot(rows, FIGURES_DIR / "cost_sensitivity.png")
    for r in rows:
        print(f"€{r['review_cost_eur']:.2f}: threshold {r['threshold']:.2f}, alerts {r['alerts']}, "
              f"total €{r['total_cost_eur']:,.0f} (keep deployed: €{r['total_cost_at_deployed_threshold_eur']:,.0f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
