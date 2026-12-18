"""Figures saved as evidence for the report."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402


def pr_curves(curves: dict, path, title="Precision-recall curves (validation)"):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (y, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        from sklearn.metrics import average_precision_score
        ax.plot(rec, prec, label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_tradeoff(table, chosen: float, path, title="Threshold trade-off (validation)"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(table["threshold"], table["precision"], label="precision")
    a1.plot(table["threshold"], table["recall"], label="recall")
    a1.plot(table["threshold"], table["f1"], label="F1")
    a1.axvline(chosen, ls="--", c="k", lw=1, label=f"chosen {chosen:.2f}")
    a1.set_xlabel("Decision threshold")
    a1.set_title("Detection vs false alarms")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a2.plot(table["threshold"], table["total_cost"], c="darkred", label="total cost")
    a2.plot(table["threshold"], table["missed_fraud_amount"], ls=":", label="missed fraud amount")
    a2.plot(table["threshold"], table["review_cost"], ls=":", label="review cost")
    a2.axvline(chosen, ls="--", c="k", lw=1)
    a2.set_xlabel("Decision threshold")
    a2.set_title("Business cost (EUR)")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion(m: dict, path, title):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["Pred legit", "Pred fraud"])
    ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
