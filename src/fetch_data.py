"""Get creditcard.csv into data/raw/ without manual steps (requirement 5).

Order of attempts:
  1. file already present           -> verify it, nothing to download
  2. Zenodo record 7395559 (CC BY 4.0, no account needed). This file is
     byte-identical to the Kaggle mlg-ulb creditcard.csv (same MD5 and size).
  3. Kaggle CLI (needs ~/.kaggle/kaggle.json)

An OpenML mirror (data_id 1597) was tried first but dropped: it has no `Time`
column, so the time-based split required by the brief is impossible.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_params

EXPECTED_ROWS, EXPECTED_FRAUDS = 284_807, 492
EXPECTED_MD5 = "e90efcb83d69faf99fcab8b0255024de"
ZENODO_URL = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"


def md5_of(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - integrity check against the published checksum, not security
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def from_zenodo(target: Path) -> bool:
    tmp = target.with_suffix(".part")
    try:
        with urllib.request.urlopen(ZENODO_URL, timeout=120) as resp, open(tmp, "wb") as out:  # noqa: S310
            shutil.copyfileobj(resp, out, length=1 << 20)
    except Exception as exc:
        print("Zenodo download failed:", exc)
        tmp.unlink(missing_ok=True)
        return False
    if md5_of(tmp) != EXPECTED_MD5:
        print("Zenodo file checksum mismatch; discarded.")
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(target)
    return True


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


def check(target: Path) -> bool:
    df = pd.read_csv(target, usecols=["Time", "Class"])
    ok = len(df) == EXPECTED_ROWS and int(df["Class"].sum()) == EXPECTED_FRAUDS
    print(f"{target.name}: {len(df):,} rows, {int(df['Class'].sum())} frauds -> {'OK' if ok else 'UNEXPECTED'}")
    return ok


def main() -> int:
    target = ROOT / load_params()["data"]["raw_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print("Data already present.")
        return 0 if check(target) else 1
    for name, fn in (("Zenodo", from_zenodo), ("Kaggle", from_kaggle)):
        print(f"Trying {name} ...", flush=True)
        if fn(target):
            return 0 if check(target) else 1
    print("Could not download. Get creditcard.csv from "
          "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/raw/.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
