"""Pedal tracking is subordinate to the longitudinal action and service brake."""

import numpy as np
import pytest

from apex.control import Tracker
from scripts.audit_brakes import estimate, scores


def observer(tau=0.05):
    return Tracker(brake_gain=18.0, brake_feedback=True, brake_observer_s=tau)


@pytest.mark.parametrize("tau", [0.0, -0.05, np.nan, np.inf])
def test_bad_constants_are_rejected_before_filtering(tau):
    with pytest.raises(ValueError):
        observer(tau)
    with np.errstate(all="raise"), pytest.raises(ValueError):
        estimate(np.zeros((3, 6)), 18.0, [tau], cascade=True)


@pytest.mark.parametrize("bias", [-1.6, -0.4, 1.8])
def test_two_stage_exact_step_response(bias):
    tracker = observer()
    tracker.braking_pedal(5.0, -0.8, 0.01, 0.0)
    elapsed = 0.0
    for step in [0.005, 0.04, 0.016, 0.01] * 8:
        elapsed += step
        pedal = tracker.braking_pedal(5.0 + bias * elapsed, -0.8, step, 0.0)
        x = elapsed / 0.05
        assert tracker.brake_bias == pytest.approx(bias * (1.0 - (1.0 + x) * np.exp(-x)))
        assert pedal == pytest.approx(min(0.0, (-0.8 - tracker.brake_bias) / 18.0))


@pytest.mark.parametrize("dt,brake", [(0.0, 0.1), (0.01, None), (0.02, np.nan), (0.01, -0.1)])
def test_bad_measurement_forgets_both_states(dt, brake):
    tracker = observer()
    for _ in range(10):
        tracker.braking_pedal(1.6, -0.9, 0.02, 0.05)
    assert 0.0 < tracker.brake_bias < tracker.brake_mid
    assert tracker.braking_pedal(1.6, -0.9, dt, brake) == pytest.approx(-0.05)
    assert tracker.brake_bias == tracker.brake_mid == 0.0
    assert tracker.braking_speed is None


def test_changing_drag_estimate_cannot_drive_or_override_hold():
    tracker = observer()
    for _ in range(80):
        tracker.braking_pedal(1.6, -0.9, 0.02, 0.05)
    assert tracker.brake_bias > 0.8
    cmd = tracker.spring_control(0.1, (0.0, 0.0), 0.02, 10.0, None, applied_brake=0.1)
    assert cmd.brake >= 0.28 and not cmd.throttle
    assert tracker.brake_bias == tracker.brake_mid == 0.0
    assert tracker.braking_speed is None
    for _ in range(10):
        tracker.braking_pedal(1.6, -0.9, 0.02, 0.05)
    assert tracker.braking_pedal(1.6, 0.2, 0.02, 0.05) == 0.0
    assert tracker.brake_bias == tracker.brake_mid == 0.0
    assert tracker.braking_speed is None


def test_audit_and_live_agree_on_irregular_frames():
    tracker = observer()
    t, v, actual = 0.0, 4.0, 0.0
    frames = [[0.0, v, 0.0, 0.0, 0.0, 0.0]]
    for dt in [0.011, 0.014, 0.026, 0.008] * 64:
        t += dt
        v += dt * (1.9 * np.tanh(t - 0.8) - 18.0 * actual)
        pedal = tracker.braking_pedal(v, -0.6, dt, actual)
        frames.append([t, v, actual, 0.0, tracker.brake_bias, 1.0])
        actual = -pedal
    result = estimate(np.array(frames), 18.0, [0.05], cascade=True)
    count, _ = scores([result], 0.35, 50.0)
    assert count > 80
    np.testing.assert_allclose(result["prediction"][:, 0], result["prediction"][:, 1], atol=1.0e-10)


@pytest.mark.parametrize("grade", [0.0, 0.08, 0.20])
def test_hold_does_not_wind_up_pedal_state_and_cannot_release_itself(grade):
    tracker = Tracker(separate_hold=True, grade_compensation=True)
    for i in range(60):
        stop = tracker.spring_control(0.01, (0.0, 0.0), 0.015, 15.0, None, grade=grade)
        assert stop.brake >= 0.28 and not stop.throttle
    assert tracker.pedal == 0.0
    # An actual forward command releases the hold. Slew still applies
    # to drive torque. A new stop immediately restores the hold.
    drive = tracker.spring_control(0.01, (0.0, 0.6), 0.015, 15.0, None, grade=grade)
    assert drive.brake == 0.0 and 0.0 < drive.throttle <= 1.6 * 0.015
    stop = tracker.spring_control(0.02, (0.0, 0.0), 0.015, 15.0, None, grade=grade)
    assert stop.brake >= 0.28 and not stop.throttle


def test_grade_continuous_across_rolling_band_but_does_not_create_start():
    tracker = Tracker(separate_hold=True, grade_compensation=True)
    assert tracker.uphill_pedal(0.12, -0.15, 0.09, 0.015, 15.0) is None
    assert tracker.uphill_pedal(0.0, 0.0, 0.09, 0.015, 15.0) is None
    assert tracker.uphill_pedal(0.41, -0.15, 0.09, 0.015, 15.0) > 0.0
    assert tracker.uphill_pedal(0.41, -0.98, 0.09, 0.015, 15.0) is None
    assert tracker.uphill_pedal(0.41, 0.1, 0.09, 0.015, 0.41) is None
