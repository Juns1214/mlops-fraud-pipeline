"""Human-approved promotion and rollback.

Promotion is deliberately NOT part of the automated pipeline: a person reads
reports/retraining/retraining_summary.json and decides.

  python -m src.promote                 # show the pending request, change nothing
  python -m src.promote --approve       # challenger -> champion, old champion -> previous-champion
  python -m src.promote --rollback      # previous-champion -> champion
"""
from __future__ import annotations

import argparse
import getpass
import sys
from datetime import datetime, timezone

import joblib
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.config import MODELS_DIR, REPORTS_DIR, load_params, read_json, write_json
from src.features import feature_columns
from src.tracking import setup_mlflow


def _swap(client, reg, new_version, old_version, params, action, reason):
    client.set_registered_model_alias(reg, "champion", new_version)
    if old_version is not None:
        client.set_registered_model_alias(reg, "previous-champion", old_version)
    mv = client.get_model_version(reg, new_version)
    model = mlflow.sklearn.load_model(f"models:/{reg}/{new_version}")
    joblib.dump(model, MODELS_DIR / "champion.joblib")
    meta = read_json(MODELS_DIR / "champion_meta.json")
    meta.update({"version": int(new_version), "run_id": mv.run_id,
                 "operating_threshold": float(mv.tags["operating_threshold"]),
                 "model_family": mv.tags.get("model_family", meta["model_family"]),
                 "trained_on": mv.tags.get("trained_on", "train").split("+"),
                 "features": feature_columns(params)})
    write_json(MODELS_DIR / "champion_meta.json", meta)

    record = {"action": action, "new_champion": int(new_version), "previous_champion": old_version,
              "approved_by": getpass.getuser(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "reason": reason}
    log_path = REPORTS_DIR / "retraining" / "promotion_log.json"
    log = read_json(log_path) if log_path.exists() else []
    log.append(record)
    write_json(log_path, log)
    client.set_model_version_tag(reg, new_version, "promoted_utc", record["timestamp_utc"])
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--approve", action="store_true")
    g.add_argument("--rollback", action="store_true")
    ap.add_argument("--reason", default="")
    args = ap.parse_args(argv)

    params = load_params()
    setup_mlflow(params)
    client = MlflowClient()
    reg = params["project"]["registered_model"]
    champ = int(client.get_model_version_by_alias(reg, "champion").version)

    if args.rollback:
        prev = int(client.get_model_version_by_alias(reg, "previous-champion").version)
        rec = _swap(client, reg, prev, champ, params, "rollback", args.reason or "manual rollback")
        print(f"Rolled back: champion is now v{prev} (v{champ} kept as previous-champion)")
        return 0

    summary = read_json(REPORTS_DIR / "retraining" / "retraining_summary.json")
    chal = summary.get("recommended_challenger")
    if chal is None:
        print("No challenger passed the gate. Champion stays v%d." % champ)
        return 0
    cand = next(c for c in summary["candidates"] if c["version"] == chal)
    print(f"Pending request: promote v{chal} (trigger: {cand['trigger_batch']} / {cand['trigger_status']})")
    print(f"  holdout PR-AUC  champion {cand['champion_holdout']['pr_auc']:.3f} -> challenger {cand['challenger_holdout']['pr_auc']:.3f}")
    print(f"  validation PR-AUC champion {cand['champion_valid_pr_auc']:.3f} -> challenger {cand['challenger_valid_pr_auc']:.3f}")
    if not args.approve:
        print("Nothing changed. Re-run with --approve to promote.")
        return 0
    rec = _swap(client, reg, chal, champ, params, "promote",
                args.reason or f"gate passed after {cand['trigger_status']} on {cand['trigger_batch']}")
    print(f"Promoted v{chal} to champion at {rec['timestamp_utc']} (v{champ} -> previous-champion)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
