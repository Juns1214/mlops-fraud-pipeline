"""Summarise monitoring decisions for a CI run page (GitHub Actions).

Prints a Markdown summary and `::warning::` / `::notice::` annotations so a
reviewer sees the overall status without opening any file. Exit code stays 0:
a RETRAIN decision is a request for human review, not a failed run.
"""
from __future__ import annotations

import sys

from src.config import REPORTS_DIR, read_json
from src.trigger import SEVERITY


def overall(decisions: list[dict], kind: str = "natural") -> str:
    statuses = [d["status"] for d in decisions if d["kind"] == kind]
    return max(statuses, key=SEVERITY.get) if statuses else "OK"


def main() -> int:
    decisions = read_json(REPORTS_DIR / "monitoring" / "trigger_decisions.json")
    retrain = read_json(REPORTS_DIR / "retraining" / "retraining_summary.json")
    status = overall(decisions)
    mismatched = [d["batch"] for d in decisions if d.get("expected") and d["expected"] != d["status"]]

    level = "notice" if status == "OK" else "warning"
    print(f"::{level} title=Monitoring status::Most severe status on natural batches: {status}")
    for d in decisions:
        if d["kind"] == "natural" and d["status"] != "OK":
            print(f"::warning title={d['batch']} {d['status']}::{'; '.join(d['reasons'])}")
    if mismatched:
        print(f"::error title=Scenario check::Unexpected decisions for {', '.join(mismatched)}")

    lines = ["## Scheduled monitoring run", "",
             f"**Most severe status on natural batches:** `{status}`", "",
             f"**Scenario self-test:** {'all scenarios gave the expected decision' if not mismatched else 'MISMATCH: ' + ', '.join(mismatched)}", "",
             f"**Retraining:** {retrain.get('status', 'n/a')}"
             + (f" – challenger v{retrain['recommended_challenger']} awaits approval" if retrain.get("recommended_challenger") else ""),
             ""]
    print("\n".join(lines))
    return 1 if mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
