import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apex.control import Plan, Tracker
from apex.longitudinal import Cruise, should_stop
from apex.spring import MODEL_DT, T
from apex.types import Pose, Prediction


@pytest.mark.parametrize("profile", ["city", "italy"])
def test_shipped_profiles_prefer_direct_braking_over_an_accelerating_path(profile):
    config = Path(__file__).parents[1] / "configs" / f"{profile}.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    assert cfg["model"]["longitudinal_source"] == "action"
    tracker = Tracker(**cfg["tracker"])
    assert tracker.cruise is not None
    pose = Pose(0.0, np.zeros(3), np.eye(3), 5.0)
    forecast = Prediction(
        np.column_stack((T * 5 + T**2 / 2, T * 0, T * 0)),
        action=(0.0, -0.8),
        details=dict(speed=5 + T, plan_long_accel=1.0, forecast_x=100.0),
    )
    for i in range(3):
        sample = Pose(i * MODEL_DT, pose.pos, pose.rotation, pose.speed)
        cmd = tracker.update(sample, Plan(sample, forecast), MODEL_DT, 0.2)
        assert tracker.cruise.target < 0
    # The EV coasts faster than the first filtered request decelerates.
    # Once demand exceeds rolling resistance both profiles need the brake.
    assert cmd.throttle == 0 and cmd.brake > 0


def test_model_stop_matches_openpilot(monkeypatch, openpilot_checkout):
    monkeypatch.syspath_prepend(str(openpilot_checkout))
    # drive_helpers only needs the two clock periods from the device runtime.
    clock = SimpleNamespace(DT_CTRL=0.01, DT_MDL=MODEL_DT)
    monkeypatch.setitem(sys.modules, "openpilot.common.realtime", clock)
    from openpilot.selfdrive.controls.lib.drive_helpers import should_stop as reference

    for speed in [0.0, 0.299, 0.3, 10.0]:
        for accel in [-2.0, 0.0, 0.0999, 0.1, 0.3]:
            assert should_stop(speed, accel) is reference(speed, accel)


def test_cruise_uses_previous_target_and_updates_once_per_frame():
    cruise = Cruise()
    target, stop = cruise.update(0.0, 10.0, 34.0, 1.5, False)
    assert target == pytest.approx(1.2 * MODEL_DT)
    assert not stop
    predicted_speed = 10.0 + 0.5 * target * MODEL_DT
    assert cruise.speed == pytest.approx(predicted_speed)
    for _ in range(10):
        assert cruise.update(0.0, 10.0, 34.0, 1.5, False) == (target, stop)
    assert cruise.speed == pytest.approx(predicted_speed)

    assert cruise.update(0.05, 10.0, 34.0, -1.5, False) == (-1.5, False)
    # A falling set speed may follow a stronger brake request immediately.
    assert cruise.update(0.10, 10.0, 7.0, 1.0, False) == (-0.5, False)
    assert cruise.update(1.0, 0.0, 34.0, 1.0, False) == pytest.approx((0.08, True))
    v_filtered = 0.5 * 0.08 * MODEL_DT * 2.0 / (2.0 + MODEL_DT)
    step = (1.6 - 0.04 * v_filtered) * MODEL_DT
    target, stop = cruise.update(1.05, 0.0, 34.0, 1.0, False)
    assert not stop and target == pytest.approx(0.08 + step)


def test_model_braking_and_stop_take_priority_over_cruise():
    cruise = Cruise()
    for i in range(50):
        target, hold = cruise.update(i * MODEL_DT, 0.0, 25.0, 0.8, True)
        assert hold
    assert target == pytest.approx(0.8)
    assert cruise.update(2.5, 1.0, 25.0, -5.0, False) == (-3.5, False)


def test_route_steering_cannot_suppress_model_curve_braking():
    tracker = Tracker(model_path=True, openpilot_cruise=True)
    p = Pose(0.0, np.zeros(3), np.eye(3), 10.0)
    plan = Plan(
        p,
        Prediction(
            np.column_stack((T * 10, T * 0, T * 0)),
            action=(0.0, 0.0),
            details=dict(speed=[10.0] * len(T), yaw_rate=[0.35] * len(T)),
        ),
    )
    for _ in range(3):
        cmd = tracker.update(p, plan, 0.01, 0.2)
        assert tracker.curve_offset == pytest.approx(-0.5 * MODEL_DT)
        assert cmd.throttle == 0 and cmd.brake > 0
    tracker.stop(0.01, "disengaged")
    assert tracker.cruise == Cruise()


def test_manual_pedal_and_hold_are_separate_from_model_history():
    tracker = Tracker(openpilot_cruise=True, separate_hold=True)
    for i in range(12):
        args = (0.0, (0.0, -0.5), 0.05, 20.0, None)
        cmd = tracker.spring_control(*args, stamp=i * MODEL_DT, start=1.5)
        assert cmd.throttle > 0 and cmd.brake == 0
        assert tracker.cruise.target < 0 and tracker.cruise.stop
    cmd = tracker.spring_control(*args, stamp=0.6)
    assert cmd.throttle == 0 and cmd.brake > 0
