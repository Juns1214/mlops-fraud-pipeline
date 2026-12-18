"""Draw the before/after workflow diagrams used in the report and slides.

    python docs/make_diagrams.py   ->  docs/figures/workflow_before.png, workflow_after.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
GREY, BLUE, GREEN, ORANGE, RED, PURPLE = "#d9d9d9", "#cfe2f3", "#d9ead3", "#fce5cd", "#f4cccc", "#e6d7f5"


def box(ax, x, y, w, h, title, sub="", colour=BLUE):  # noqa: PLR0913
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=colour, ec="#444", lw=1.1))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center", fontsize=9.5, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=7.3, style="italic", color="#333")


def arrow(ax, x1, y1, x2, y2, text="", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, lw=1.1,
                                 color="#333", linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7, color="#333")


def before():
    fig, ax = plt.subplots(figsize=(13, 2.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    steps = [("creditcard.csv", "manual download"), ("EDA + checks", "in notebook cells"),
             ("Random split", "shuffled 64/16/20"), ("Train 5 models", "RF, AdaBoost, CatBoost,\nXGBoost, LightGBM"),
             ("ROC-AUC only", "hard labels, 0.5 cut-off"), ("Printed output", "nothing saved")]
    w, h, gap, y = 1.75, 1.1, 0.35, 0.8
    for i, (t, s) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        box(ax, x, y, w, h, t, s, GREY)
        if i:
            arrow(ax, x - gap, y + h / 2, x, y + h / 2)
    ax.text(6.5, 2.3, "Original workflow (gpreda Kaggle notebook) – manual, run top-to-bottom", ha="center", fontsize=11, weight="bold")
    ax.text(6.5, 0.3, "No validation · no tracking · no saved model · no threshold choice · no monitoring · no retraining",
            ha="center", fontsize=8.5, color="#a61c00")
    fig.savefig(OUT / "workflow_before.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def after():
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.text(7.5, 7.9, "Reorganised MLOps workflow (Nordlys Pay) – orchestrated by DVC, tracked in MLflow, tested in GitHub Actions",
            ha="center", fontsize=12, weight="bold")
    w, h = 1.95, 1.05
    # Row 1: training path
    r1 = [("Data ingestion", "fetch_data + time split", GREEN), ("Data validation", "Pandera schema", GREEN),
          ("Feature processing", "log_amount, hour", BLUE), ("Model training", "LR · RF · XGBoost", BLUE),
          ("Evaluation", "PR-AUC, recall, cost", BLUE), ("Threshold selection", "min cost, recall ≥ 0.70", BLUE)]
    y1 = 6.1
    xs1 = [0.25 + i * 2.45 for i in range(len(r1))]
    for x, (t, s, c) in zip(xs1, r1):
        box(ax, x, y1, w, h, t, s, c)
    for a, b in zip(xs1, xs1[1:]):
        arrow(ax, a + w, y1 + h / 2, b, y1 + h / 2)
    # MLflow band
    ax.add_patch(FancyBboxPatch((xs1[2], 4.85), xs1[5] + w - xs1[2], 0.7, boxstyle="round,pad=0.02",
                                fc=PURPLE, ec="#444", lw=1))
    ax.text((xs1[2] + xs1[5] + w) / 2, 5.2, "MLflow tracking: params · metrics · figures · models  →  Model Registry (champion)",
            ha="center", va="center", fontsize=9, weight="bold")
    for x in xs1[3:]:
        arrow(ax, x + w / 2, y1, x + w / 2, 5.55)
    # Row 2: production path
    y2 = 2.85
    r2 = [("New batch", "prod_1..4 / scenarios", GREEN), ("Batch validation", "fail → QUARANTINE", GREEN),
          ("Batch inference", "models:/…@champion", BLUE), ("Drift monitoring", "PSI/KS · Evidently", ORANGE),
          ("Retraining trigger", "OK · warning · alert · retrain", ORANGE), ("Challenger retrain", "+ promotion gate", RED)]
    xs2 = xs1
    for x, (t, s, c) in zip(xs2, r2):
        box(ax, x, y2, w, h, t, s, c)
    for a, b in zip(xs2, xs2[1:]):
        arrow(ax, a + w, y2 + h / 2, b, y2 + h / 2)
    arrow(ax, xs1[2] + w / 2, 4.85, xs2[2] + w / 2, y2 + h, "load @champion", ls="--")
    # Row 3: governance
    y3 = 0.75
    box(ax, xs2[5], y3, w, h, "Human approval", "promote / rollback", RED)
    box(ax, xs2[3], y3, w * 2 + 0.5, h, "Updated model version", "registry alias champion → new version, old → previous-champion", PURPLE)
    arrow(ax, xs2[5] + w / 2, y2, xs2[5] + w / 2, y3 + h, "gate passed")
    arrow(ax, xs2[5], y3 + h / 2, xs2[3] + w * 2 + 0.5, y3 + h / 2)
    box(ax, xs2[0], y3, w * 2 + 0.5, h, "Reproducibility layer", "Git · DVC (dvc.lock) · params.yaml · Docker · CI · pytest", GREY)
    # Legend
    for i, (c, t) in enumerate([(GREEN, "data"), (BLUE, "modelling"), (PURPLE, "tracking / registry"),
                                (ORANGE, "monitoring"), (RED, "retraining governance")]):
        ax.add_patch(FancyBboxPatch((0.3 + i * 2.2, 0.08), 0.3, 0.25, boxstyle="round,pad=0.01", fc=c, ec="#444"))
        ax.text(0.7 + i * 2.2, 0.2, t, va="center", fontsize=8)
    fig.savefig(OUT / "workflow_after.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    before()
    after()
    print("Saved", OUT / "workflow_before.png", "and", OUT / "workflow_after.png")
