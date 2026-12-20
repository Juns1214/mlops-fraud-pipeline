"""Create labelled test scenarios for the monitoring and trigger logic.

The public data covers only two days, so it cannot show long-term drift.
To test that each trigger fires when it should, copies of a real production
batch (prod_1) are modified in controlled ways. These are clearly labelled
SIMULATIONS (file prefix `scn_`) and are never used for training the
champion model.

| Scenario            | Change made                                        | Expected decision   |
|---------------------|----------------------------------------------------|---------------------|
| scn_normal          | none                                               | OK                  |
| scn_amount_shift    | Amount x3 for every row                            | DRIFT_WARNING       |
| scn_concept_drift   | fraud rows pulled toward legitimate behaviour      | PERFORMANCE_ALERT   |
| scn_covariate_shift | 60% of PCA features shifted by +1 SD, all rows     | RETRAIN             |
| scn_bad_quality     | nulls, negative amounts, out-of-range values       | QUARANTINE          |
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import BATCH_DIR, DATA_REPORTS_DIR, PROCESSED_DIR, SCENARIO_DIR, load_params, write_json
from src.validate import PCA_COLS

EXPECTED = {
    "scn_normal": "OK",
    "scn_amount_shift": "DRIFT_WARNING",
    "scn_concept_drift": "PERFORMANCE_ALERT",
    "scn_covariate_shift": "RETRAIN",
    "scn_bad_quality": "QUARANTINE",
}


def amount_shift(df, scale):
    out = df.copy()
    out["Amount"] = (out["Amount"] * scale).round(2)
    return out


def concept_drift(df, reference, shrink):
    """Move fraud rows a fraction `shrink` of the way to the legitimate mean.

    Fraud starts to look like normal behaviour (e.g. fraudsters adapting).
    Only ~0.1% of rows change, so feature drift stays low while recall falls:
    the case that only label-based monitoring can catch.
    """
    out = df.copy()
    legit_mean = reference.loc[reference["Class"] == 0, PCA_COLS].mean()
    fraud = out["Class"] == 1
    out.loc[fraud, PCA_COLS] = (
        out.loc[fraud, PCA_COLS] * (1 - shrink) + legit_mean.values * shrink
    )
    return out


def covariate_shift(df, reference, frac, n_sd, seed):
    """Shift a random subset of PCA features for every row by n_sd standard deviations."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    cols = list(rng.choice(PCA_COLS, size=int(round(frac * len(PCA_COLS))), replace=False))
    out[cols] = out[cols] + n_sd * reference[cols].std().values
    return out, sorted(cols, key=lambda c: int(c[1:]))


def bad_quality(df, seed):
    out = df.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(out), 50, replace=False)
    out.loc[out.index[idx[:20]], "V5"] = np.nan          # missing values
    out.loc[out.index[idx[20:35]], "Amount"] = -1.0      # impossible amounts
    out.loc[out.index[idx[35:]], "V10"] = 9_999.0        # out-of-range values
    return out


def main() -> int:
    params = load_params()
    sc = params["scenarios"]
    seed = params["project"]["seed"]
    base = pd.read_parquet(BATCH_DIR / f"{sc['base_batch']}.parquet")
    reference = pd.read_parquet(PROCESSED_DIR / "valid.parquet")

    shifted, shifted_cols = covariate_shift(base, reference, sc["covariate_shift_frac"], sc["covariate_shift_sd"], seed)
    batches = {
        "scn_normal": base.copy(),
        "scn_amount_shift": amount_shift(base, sc["amount_scale"]),
        "scn_concept_drift": concept_drift(base, reference, sc["concept_shrink"]),
        "scn_covariate_shift": shifted,
        "scn_bad_quality": bad_quality(base, seed),
    }
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in batches.items():
        df.to_parquet(SCENARIO_DIR / f"{name}.parquet", index=False)

    write_json(DATA_REPORTS_DIR / "scenarios.json", {
        "base_batch": sc["base_batch"],
        "expected_decisions": EXPECTED,
        "covariate_shift_columns": shifted_cols,
        "settings": sc,
        "note": "Simulated batches for testing monitoring and trigger logic only.",
    })
    print("Wrote scenarios:", ", ".join(batches))
    return 0


if __name__ == "__main__":
    sys.exit(main())
