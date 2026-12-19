"""Run every pipeline stage in order without DVC.

`dvc repro` is the recommended way (it skips unchanged stages and records
hashes in dvc.lock). This script is a plain-Python fallback that does the
same steps, e.g. on a machine where DVC is not installed.

    python run_pipeline.py             # full pipeline
    python run_pipeline.py --from monitor
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time

STAGES = [
    ("fetch_data", "src.fetch_data"),
    ("validate", "src.validate"),
    ("ingest", "src.ingest"),
    ("train", "src.train"),
    ("imbalance", "src.imbalance"),
    ("baseline_replica", "src.baseline_replica"),
    ("explain", "src.explain"),
    ("simulate_scenarios", "src.simulate_batches"),
    ("monitor", "src.monitor"),
    ("retrain", "src.retrain"),
    ("manifest", "src.manifest"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=STAGES[0][0], choices=[s for s, _ in STAGES])
    args = ap.parse_args()
    names = [s for s, _ in STAGES]
    for name, module in STAGES[names.index(args.start):]:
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
