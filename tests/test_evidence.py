"""Consistency checks on the committed evidence in reports/.

These guard against the report or slides quoting results that the current
pipeline no longer produces. They are skipped if the pipeline has not run.
"""
import json
from pathlib import Path

import pytest

from src.simulate_batches import EXPECTED

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _load(rel):
    p = REPORTS / rel
    if not p.exists():
        pytest.skip(f"{rel} not generated yet")
    return json.loads(p.read_text(encoding="utf-8"))


def test_every_scenario_gets_its_expected_decision():
    decisions = {d["batch"]: d["status"] for d in _load("monitoring/trigger_decisions.json")}
    for batch, expected in EXPECTED.items():
        assert decisions[batch] == expected, batch


def test_natural_scenario_copy_matches_its_source():
    s = {b["batch"]: b for b in _load("monitoring/monitoring_summary.json")["batches"]}
    assert s["scn_normal"]["pr_auc"] == pytest.approx(s["prod_1"]["pr_auc"])


def test_recommended_challenger_passed_the_gate():
    summary = _load("retraining/retraining_summary.json")
    rec = summary.get("recommended_challenger")
    if rec is not None:
        cand = next(c for c in summary["candidates"] if c["version"] == rec)
        assert cand["gate"]["passed"]


def test_champion_threshold_is_in_range():
    champ = _load("training/champion.json")
    assert 0 < champ["operating_threshold"] < 1


def test_raw_validation_passed():
    assert _load("data/raw_validation.json")["passed"]
