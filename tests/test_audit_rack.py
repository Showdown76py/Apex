"""Synthetic delayed steering, independent of the simulator or Logitech."""

import json

import numpy as np
import pytest

from scripts import audit_rack as rack


def arc(side=1.0):
    # This plant has a pure 60 ms rack delay and 40 ms yaw delay.
    t = np.arange(0.0, 12.0, 0.005)

    def steering(x):
        return side * (0.32 * np.sin(4 * x) + 0.12 * np.cos(7 * x) + 0.07 * np.sin(3 * x))

    command = steering(t)
    observed = steering(t - 0.060)
    w = 6.0 * np.tan(np.radians(33.0 * steering(t - 0.100))) / 2.8
    yaw = np.cumsum(w) * 0.005 - w * 0.0025
    return np.column_stack(
        (
            t,
            0 * t + 6.0,
            command * 510.0,
            observed * 510.0,
            np.cos(yaw),
            np.sin(yaw),
            0 * t,
            0 * t,
            0 * t,
            0 * t + 1.0,
        )
    )


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_identify_delays_on_analytic_vehicle(side):
    p = rack.pairs(arc(side), 2.8, 510.0, span=0.03)
    r = rack.identify([p])
    assert [r[k]["ms"] for k in ("command_rack", "rack_yaw", "command_yaw")] == [60, 40, 100]
    assert all(v["equivalent"] == pytest.approx(33.0, abs=0.05) for v in r["sides"])
    assert r["by_speed"][2]["n"] > 500
    assert r["by_speed"][3] is None
    json.dumps(r, allow_nan=False)


def test_no_interpolation_through_gaps_stationary_or_invalid_pose():
    x = arc()
    assert rack.pairs(x[:40], 2.8, 510.0) is None
    assert rack.pairs(np.delete(x, slice(60, 100), axis=0), 2.8, 510.0) is None
    for col, val in [(0, np.nan), (1, 0.0), (9, 0.0)]:
        b = x.copy()
        b[:, col] = val
        assert rack.pairs(b, 2.8, 510.0) is None
    with pytest.raises(ValueError):
        rack.identify([])
    line = x.copy()
    line[:, 4:6] = (1.0, 0.0)
    with pytest.raises(ValueError):
        rack.identify([rack.pairs(line, 2.8, 510.0)])


def test_split_on_manual_resets_destinations_and_geometry(monkeypatch):
    def tick(t, manual=False, reset=0):
        return dict(
            event="tick",
            mode="Autonome",
            wheel=dict(manual_steer=manual),
            cmd=dict(steering=0.3),
            sensor=dict(
                t=t,
                vel=[4.0, 0.0, 0.0],
                forward=[1.0, 0.0, 0.0],
                up=[0.0, 0.0, 1.0],
                reset_id=reset,
                steering_deg=70.0,
            ),
        )

    rec = [
        dict(event="trial"),
        tick(0.0),
        tick(0.02),
        tick(0.04, True),
        tick(0.06),
        tick(0.08, reset=1),
        tick(0.25),
        dict(event="destination"),
        tick(0.26),
        dict(event="trial", wheelbase=3.0, steering_lock=360.0),
        tick(0.28),
        tick(0.30),
    ]
    monkeypatch.setattr(rack, "rows", lambda folder: iter(rec))
    assert len(list(rack.segments(None))) == 1
    blocks = list(rack.segments(None, geometry=(2.8, 510.0)))
    assert [len(x) for x, _, _ in blocks] == [2, 1, 1, 1, 1, 2]
    assert blocks[0][1:] == (2.8, 510.0)
    assert blocks[-1][1:] == (3.0, 360.0)
    assert blocks[-1][0][0, 2] == pytest.approx(108.0)
