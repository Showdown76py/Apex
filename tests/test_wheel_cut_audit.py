"""An idle counter never masquerades as fresh motor output."""

import pytest

from scripts.audit_wheel_cuts import summarize


def capture():
    keys = "wall rim game target raw filtered writes age release_speed last_percent brake buttons".split()
    samples = [
        [t, r, -5.0, -12.0, 10.0, 15.0, count, age, 32.0, -21.0, 0.0, 0]
        for t, r, count, age in (
            (10.0, -26.0, 300, 0.005),
            (10.005, -22.0, 301, 0.005),
            (10.01, -20.0, 302, 0.005),
            (10.015, -20.0, 302, 0.010),
            (10.020, -20.0, 303, 0.005),
        )
    ]
    return dict(t=85.0, reason="example", fields=keys, samples=samples)


def test_timeline_uses_write_stamps_not_poll_timestamps():
    result = summarize(capture(), 80.0, 0.018)
    assert result["at"] == 5.0 and result["lag_deg"] == 15.0
    assert result["window"] == dict(
        requested_ms=18.0,
        sampled_ms=15.0,
        travel_deg=2.0,
        spread_deg=2.0,
        writes=2,
        min_percent=21.0,
        max_percent=21.0,
        max_gap_ms=10.0,
    )
    assert result["last_write_ms"] == 5.0


def test_one_sample_cannot_prove_a_stall():
    r = capture()
    r["samples"] = [r["samples"][-1]]
    r["samples"][0][2] = r["samples"][0][7] = None
    result = summarize(r, 80.0)
    assert result["window"]["sampled_ms"] == result["window"]["writes"] == 0
    assert result["window"]["min_percent"] is result["window"]["max_gap_ms"] is None
    assert result["last_write_ms"] is result["lag_deg"] is None


@pytest.mark.parametrize(
    "index,value", [(0, 10.0), (1, float("nan")), (6, 311), (6, 2), (7, 0.5), (7, None)]
)
def test_bad_trace_is_not_used_for_diagnosis(index, value):
    r = capture()
    r["samples"][-1][index] = value
    with pytest.raises(ValueError):
        summarize(r, 80.0)
