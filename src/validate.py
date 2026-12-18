"""Data validation with Pandera (requirement 6: detect data-quality issues
before training or inference).

Two layers of checks:
* column-level schema: presence, dtype, nulls, value ranges, allowed labels;
* dataset-level checks: row count, fraud rate, duplicate share.

`validate_frame` never raises; it returns a JSON-friendly report so that the
pipeline can decide whether to stop (raw data) or quarantine a batch
(production data).
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

from src.config import REPORTS_DIR, ROOT, load_params, write_json

PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *PCA_COLS, "Amount", "Class"]

# Bounds are deliberately wide: they catch corrupted values (e.g. a unit or
# sign error) without rejecting genuine outliers. Observed |V| max is ~120,
# observed Amount max is 25,691.16.
PCA_ABS_MAX = 150.0
AMOUNT_MAX = 50_000.0
TIME_MAX = 2 * 24 * 3600 + 3600  # two days of data plus a margin


def build_schema(require_label: bool = True) -> pa.DataFrameSchema:
    """Column-level schema. Production batches may arrive without labels."""
    columns = {
        "Time": Column(float, [Check.in_range(0, TIME_MAX)], nullable=False, coerce=True),
        "Amount": Column(float, [Check.in_range(0, AMOUNT_MAX)], nullable=False, coerce=True),
        **{
            c: Column(float, [Check.in_range(-PCA_ABS_MAX, PCA_ABS_MAX)], nullable=False, coerce=True)
            for c in PCA_COLS
        },
    }
    columns["Class"] = Column(
        int, [Check.isin([0, 1])], nullable=False, coerce=True, required=require_label
    )
    return pa.DataFrameSchema(columns, strict=True, name="creditcard_transactions")


def dataset_checks(df: pd.DataFrame, params: dict, require_label: bool = True) -> list[dict]:
    """Checks on the whole table rather than single values."""
    cfg = params.get("validation", {})
    results = []

    min_rows = cfg.get("min_rows", 1000)
    results.append({
        "check": "row_count",
        "passed": len(df) >= min_rows,
        "observed": len(df),
        "expected": f">= {min_rows}",
    })

    dup_share = float(df.duplicated().mean()) if len(df) else 0.0
    max_dup = cfg.get("max_duplicate_share", 0.02)
    results.append({
        "check": "duplicate_share",
        "passed": dup_share <= max_dup,
        "observed": round(dup_share, 5),
        "expected": f"<= {max_dup}",
    })

    if require_label and "Class" in df.columns:
        rate = float(pd.to_numeric(df["Class"], errors="coerce").mean())
        lo, hi = cfg.get("fraud_rate_range", [0.0003, 0.02])
        results.append({
            "check": "fraud_rate",
            "passed": bool(lo <= rate <= hi),
            "observed": round(rate, 6),
            "expected": f"between {lo} and {hi}",
        })
    return results


def validate_frame(df: pd.DataFrame, params: dict, require_label: bool = True, name: str = "data") -> dict:
    """Run schema + dataset checks and return a report (never raises)."""
    schema = build_schema(require_label=require_label)
    schema_errors: list[dict] = []
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        fc = exc.failure_cases
        grouped = (
            fc.assign(column=fc["column"].fillna("<table>"))
            .groupby(["column", "check"], dropna=False)
            .size()
            .reset_index(name="n_failures")
        )
        schema_errors = grouped.to_dict(orient="records")

    ds = dataset_checks(df, params, require_label=require_label)
    passed = not schema_errors and all(c["passed"] for c in ds)
    return {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "schema_passed": not schema_errors,
        "schema_errors": schema_errors,
        "dataset_checks": ds,
        "passed": bool(passed),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate the raw transaction file.")
    parser.add_argument("--path", default=None, help="CSV to validate (default: params data.raw_path)")
    args = parser.parse_args(argv)

    params = load_params()
    path = args.path or ROOT / params["data"]["raw_path"]
    df = pd.read_csv(path)
    report = validate_frame(df, params, require_label=True, name="raw")
    write_json(REPORTS_DIR / "validation" / "raw_validation.json", report)
    status = "PASSED" if report["passed"] else "FAILED"
    print(f"Raw data validation {status}: {report['rows']:,} rows, {len(report['schema_errors'])} schema error group(s)")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
