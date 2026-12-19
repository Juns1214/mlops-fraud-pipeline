"""Overall monitoring status is the most severe natural-batch status."""
from src.report_status import overall


def test_overall_takes_most_severe_natural_status():
    d = [{"kind": "natural", "status": "OK"}, {"kind": "natural", "status": "PERFORMANCE_ALERT"},
         {"kind": "simulated", "status": "RETRAIN"}]
    assert overall(d) == "PERFORMANCE_ALERT"


def test_overall_ok_when_no_batches():
    assert overall([]) == "OK"
