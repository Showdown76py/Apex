"""An explicit engagement can get help once, before the car starts moving."""

from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from apex.control import Plan
from apex.spring import T
from apex.supervision import Mode, Supervisor
from apex.types import Pose, Prediction


def session():
    sup = Supervisor(
        dict(
            web_drive=True,
            rolling_engage=True,
            realtime=True,
            max_age=0.2,
            wheel=dict(enabled=False),
            hesitant_start=True,
            tracker=dict(model_path=True, separate_hold=True),
        )
    )
    wheel = Mock()
    wheel.snapshot.return_value = SimpleNamespace(
        connected=False, fault="", throttle=0.0, brake=0.0
    )
    sup.nav.remaining = 75.0
    sup.engage()
    sup.service(Mock(), wheel)
    return sup


def frame(s, t, *, speed=0.0, action=0.03, lead=False, travel=1.0, complete=True):
    p = Pose(t, np.zeros(3), np.eye(3), speed)
    velocity = travel * T
    points = np.column_stack((velocity * T * 0.5, T * 0.0, T * 0.0))
    details = dict(
        speed=velocity.tolist(),
        history=20,
        image_pair_complete=complete,
        lead_prob=[float(lead)],
        lead_xy=[4.0, 0.0],
        lead_xy_std=[1.0, 0.0],
    )
    s.plan = Plan(p, Prediction(points, action=(0.0, action), details=details))
    s.mode, s.last_good = Mode.AUTO, perf_counter()
    return s.tick(p, 0.05)


def test_one_nudge_after_a_confirmed_hold_then_a_normal_stop():
    s = session()
    for i in range(12):
        assert frame(s, i * 0.05).brake
    assert frame(s, 0.6).throttle > 0.0
    assert s.status == "Aide au démarrage"
    assert frame(s, 0.65, speed=0.31).throttle
    assert frame(s, 0.9, speed=1.0) is not None
    assert not s.departing
    for i in range(20):
        cmd = frame(s, 1.0 + i * 0.05)
        assert not cmd.throttle and cmd.brake


def test_a_stalled_car_gets_no_repeated_push():
    s = session()
    gas = [frame(s, i * 0.05).throttle for i in range(200)]
    high = np.flatnonzero(gas)
    assert len(high) > 0 and high[-1] < len(gas) - 1
    assert (np.diff(high) == 1).all()
    assert not s.departing


@pytest.mark.parametrize("action", [-0.08, -0.115])
def test_small_standstill_bias_with_a_forward_forecast_gets_one_short_pulse(action):
    s = session()
    s.tracker.wheelbase = 2.68
    gas = [frame(s, i * 0.05, action=action, travel=0.12).throttle for i in range(60)]
    high = np.flatnonzero(gas)
    assert len(high) and np.all(np.diff(high) == 1)
    assert 0.0 < (high[-1] - high[0]) * 0.05 <= s.start_horizon
    assert not s.departing


@pytest.mark.parametrize("block", [dict(lead=True), dict(complete=False), dict(action=-0.2)])
def test_losing_clearance_or_vision_during_the_pulse_cancels_it(block):
    s = session()
    for i in range(13):
        cmd = frame(s, i * 0.05, action=-0.08)
    assert cmd.throttle > 0
    assert not frame(s, 0.65, **block).throttle
    assert not s.departing
    for i in range(15, 35):
        assert not frame(s, i * 0.05).throttle


@pytest.mark.parametrize(
    "blocked", [dict(action=-0.25), dict(lead=True), dict(travel=0.0), dict(complete=False)]
)
def test_no_help_without_evidence_of_departure(blocked):
    s = session()
    for i in range(20):
        assert not frame(s, i * 0.05, **blocked).throttle


def test_nearby_vehicle_ends_an_active_attempt():
    s = session()
    for i in range(14):
        cmd = frame(s, i * 0.05)
    assert cmd.throttle > 0.0
    assert frame(s, 0.7, lead=True).brake
    for i in range(20):
        assert frame(s, 1.0 + 0.05 * i).brake


def test_a_timeout_cannot_turn_a_long_wait_into_a_launch():
    s = session()
    for t in (0.0, T[-1], T[-1] + 1.0):
        assert frame(s, t, lead=t == 0.0).brake
    assert not s.departing


def test_a_lead_moving_off_late_does_not_trigger_a_pedal_pulse():
    s = session()
    for i in range(50):
        assert not frame(s, 0.05 * i, lead=i < 20, action=-0.08).throttle
    assert not s.departing


def test_motion_started_by_the_model_consumes_the_pulse_before_it_can_begin():
    s = session()
    frame(s, 0.0, action=0.4)
    frame(s, 0.1, speed=0.35, action=0.4)
    assert not s.departing
    for i in range(3, 25):
        assert not frame(s, 0.05 * i, action=-0.08).throttle


@pytest.mark.parametrize("event", ["motion", "pedal", "replan", "stale", "wait"])
def test_other_input_consumes_the_permission(event):
    s = session()
    frame(s, 0.0)
    if event == "replan":
        s.replan()
    elif event == "motion":
        frame(s, 0.1, speed=3.0)
    elif event == "wait":
        s.advice.advice.append(("wait", 0.0))
        frame(s, 0.1)
        s.advice.advice.clear()
    elif event == "pedal":
        s.pedal_request = 1.0
        frame(s, 0.1)
        s.pedal_request = 0.0
    else:
        s.tick(Pose(0.21, np.zeros(3), np.eye(3), 0.0), 0.01)
    assert not s.departing
    for i in range(20):
        assert not frame(s, 0.23 + 0.05 * i).throttle


def test_assist_is_opt_in_and_web_only():
    for overrides in (
        {},
        dict(hesitant_start=True),
        dict(virtual_demo=False, wheel=dict(enabled=True)),
    ):
        assert not Supervisor(overrides).hesitant_start


def test_a_positive_prediction_does_not_end_the_start_before_the_car_moves():
    s = session()
    for i in range(13):
        cmd = frame(s, i * 0.05)
    assert cmd.throttle > 0
    deadline = s.departure.deadline
    pulse = frame(s, 0.65, action=1.5, speed=0.1)
    assert pulse.throttle > 0 and not pulse.brake
    assert frame(s, 0.7, action=0.03, speed=0.2).throttle > 0
    assert s.departure.deadline == deadline
    assert frame(s, 0.75, action=-0.2, speed=0.2).brake
    assert not s.departing


def test_a_normal_launch_needs_no_help():
    s = session()
    for i in range(18):
        frame(s, i * 0.05, action=0.4)
        assert s.departure.deadline is None
        assert s.status != "Aide au démarrage"
