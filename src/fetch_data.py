"""Get creditcard.csv into data/raw/ without manual steps (requirement 5).

Order of attempts:
  1. file already present           -> nothing to do
  2. Kaggle CLI (needs ~/.kaggle/kaggle.json)
  3. OpenML mirror of the same ULB dataset (data_id 1597), no account needed

The OpenML copy holds the same 284,807 rows, but number formatting differs,
so its SHA-256 differs from the Kaggle file. Row count and fraud count are
checked instead, and ingestion only warns about the hash.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_params

EXPECTED_ROWS, EXPECTED_FRAUDS = 284_807, 492
COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


def from_kaggle(target: Path) -> bool:
    if shutil.which("kaggle") is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud", "-p", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("Kaggle download failed:", r.stderr.strip()[:200])
            return False
        with zipfile.ZipFile(next(Path(tmp).glob("*.zip"))) as z:
            z.extract("creditcard.csv", target.parent)
    return True


def from_openml(target: Path) -> bool:
    try:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    except Exception as exc:
        print("OpenML download failed:", exc)
        return False
    df["Class"] = pd.to_numeric(df["Class"].astype(str).str.strip("'\""), errors="raise").astype(int)
    df = df[COLUMNS]
    df.to_csv(target, index=False)
    return True


def check(target: Path) -> bool:
    df = pd.read_csv(target, usecols=["Class"])
    ok = len(df) == EXPECTED_ROWS and int(df["Class"].sum()) == EXPECTED_FRAUDS
    print(f"{target.name}: {len(df):,} rows, {int(df['Class'].sum())} frauds -> {'OK' if ok else 'UNEXPECTED'}")
    return ok


def main() -> int:
    target = ROOT / load_params()["data"]["raw_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print("Data already present.")
        return 0 if check(target) else 1
    for name, fn in (("Kaggle", from_kaggle), ("OpenML", from_openml)):
        print(f"Trying {name} ...")
        if fn(target):
            return 0 if check(target) else 1
    print("Could not download. Download creditcard.csv from "
          "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/raw/.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
