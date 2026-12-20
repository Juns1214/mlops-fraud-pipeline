"""Run every pipeline stage in order without DVC.

`dvc repro` is the recommended way (it skips unchanged stages and records
hashes in dvc.lock). This script is a plain-Python fallback that does the
same steps, e.g. inside the Docker image, where DVC has no Git repository.

The stage list is read from dvc.yaml, so both runners always run the same
stages in the same order; downloading the data comes first.

    python run_pipeline.py             # full pipeline
    python run_pipeline.py --from monitor
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_stages() -> list[tuple[str, str]]:
    """(stage name, module) pairs: data download first, then dvc.yaml in file order."""
    with open(ROOT / "dvc.yaml", encoding="utf-8") as fh:
        stages = yaml.safe_load(fh)["stages"]
    pairs = [("fetch_data", "src.fetch_data")]
    for name, spec in stages.items():
        cmd = spec["cmd"].split()
        if cmd[:2] != ["python", "-m"] or len(cmd) != 3:
            raise ValueError(f"stage '{name}': expected 'python -m <module>', got '{spec['cmd']}'")
        pairs.append((name, cmd[2]))
    return pairs


def main() -> int:
    stages = load_stages()
    names = [s for s, _ in stages]
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=names[0], choices=names)
    args = ap.parse_args()
    for name, module in stages[names.index(args.start):]:
        print(f"\n=== {name} ===", flush=True)
        t0 = time.perf_counter()
        mod = importlib.import_module(module)
        code = mod.main([]) if "argv" in mod.main.__code__.co_varnames else mod.main()
        if code:
            print(f"Stage '{name}' failed with exit code {code}; stopping.")
            return code
        print(f"--- {name} done in {time.perf_counter() - t0:.0f}s")
    print("\nPipeline finished. Next: review reports/retraining/retraining_summary.json, "
          "then `python -m src.promote --approve` if you agree.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
