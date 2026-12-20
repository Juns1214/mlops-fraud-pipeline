"""Repeatable data ingestion with a time-based split (requirements 1 and 5).

Rows are ordered by `Time` and cut into:
  train (oldest) -> valid -> prod_1 ... prod_N (newest).
Each later slice plays the role of a new batch arriving after the model
was trained, so evaluation never uses "future" data for training.
"""
from __future__ import annotations

import sys
import warnings

import pandas as pd

from src.config import BATCH_DIR, DATA_REPORTS_DIR, PROCESSED_DIR, ROOT, load_params, sha256_of, write_json


def time_split(df: pd.DataFrame, params: dict) -> dict[str, pd.DataFrame]:
    """Split into disjoint, time-ordered slices that together keep every row."""
    d = params["data"]
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * d["train_frac"])
    valid_end = train_end + int(n * d["valid_frac"])
    parts = {"train": ordered.iloc[:train_end], "valid": ordered.iloc[train_end:valid_end]}

    prod = ordered.iloc[valid_end:]
    k = d["n_prod_batches"]
    if k < 1:
        raise ValueError("n_prod_batches must be >= 1")
    for i in range(k):
        lo, hi = i * len(prod) // k, (i + 1) * len(prod) // k
        parts[f"prod_{i + 1}"] = prod.iloc[lo:hi]

    if sum(len(p) for p in parts.values()) != n:
        raise AssertionError("time split lost or duplicated rows")
    return {name: p.reset_index(drop=True) for name, p in parts.items()}


def summarise(parts: dict[str, pd.DataFrame]) -> list[dict]:
    rows = []
    for name, p in parts.items():
        rows.append({
            "split": name,
            "rows": len(p),
            "frauds": int(p["Class"].sum()),
            "fraud_rate_pct": round(100 * p["Class"].mean(), 4),
            "time_start_h": round(p["Time"].min() / 3600, 2),
            "time_end_h": round(p["Time"].max() / 3600, 2),
        })
    return rows


def main() -> int:
    params = load_params()
    raw = ROOT / params["data"]["raw_path"]
    if not raw.exists():
        print(f"Missing {raw}. Run `python -m src.fetch_data` or copy creditcard.csv there.")
        return 1

    digest = sha256_of(raw)
    if digest != params["data"]["expected_sha256"]:
        warnings.warn("creditcard.csv differs from the expected Kaggle file (sha256 mismatch)")

    parts = time_split(pd.read_csv(raw), params)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for name, p in parts.items():
        target = (PROCESSED_DIR if name in ("train", "valid") else BATCH_DIR) / f"{name}.parquet"
        p.to_parquet(target, index=False)

    summary = summarise(parts)
    write_json(DATA_REPORTS_DIR / "ingestion_summary.json", {"raw_sha256": digest, "splits": summary})
    print(pd.DataFrame(summary).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
