"""Cross-check the optional openpilot Standard longitudinal preference."""

import numpy as np
import pytest

from apex.control import Tracker
from apex.spring import MODEL_DT


def test_standard_acceleration_matches_openpilot_recurrence():
    tracker = Tracker(standard_accel=True)
    ahead = None
    bias = 0.0
    for i, x in enumerate([55.0] * 22 + [110.0] * 25 + [7.0] * 15 + [140.0] * 30):
        curve = -0.5 if 73 <= i < 75 else 0.0
        tracker._model_acceleration(0.85, 0.01, i * MODEL_DT, curve, 5.0, x)
        signal = x / 10.0 - 5.0
        ahead = signal if ahead is None else (6.0 * ahead + signal) / 7.0
        gate = np.interp(ahead, [-0.5, 1.0], [0.0, 1.0]) if tracker.curve_offset == 0.0 else 0.0
        bias = (min(bias, 0.15 * gate) * 20.0 + 0.15 * gate) / 21.0
        assert tracker.accel_delta == pytest.approx(
            bias + 0.1 * gate * max(0.0, tracker.acceleration)
        )
        last = tracker.accel_delta
        tracker._model_acceleration(0.85, 0.01, i * MODEL_DT, curve, 5.0, x)
        assert tracker.accel_delta == last
        if tracker.curve_offset != 0.0:
            assert last == 0.0


def test_stop_pedal_and_discontinuity_win_over_preference():
    tracker = Tracker(standard_accel=True)
    for i in range(30):
        cmd = tracker.spring_control(
            0.0, (0.0, 0.05), 0.05, 10.0, None, stamp=i * 0.05, forecast_x=90.0
        )
        assert cmd.throttle == 0.0 and cmd.brake and cmd.intervention == "Arrêt du modèle"
    assert tracker.accel_delta > 0.05
    tracker._model_acceleration(1.0, 0.05, 4.0, 0.0, 5.0, 12.0)
    assert tracker.accel_delta == 0.0
    tracker.stop(0.05, "stop")
    assert tracker.plan_ahead is None
    tracker._model_acceleration(1.0, 0.05, 4.1, 0.0, 5.0, 140.0)
    assert tracker.accel_delta > 0.0
    tracker._model_acceleration(1.0, 0.05, 4.2, 0.0, 5.0, None)
    assert tracker.accel_delta == 0.0 and tracker.plan_ahead is None


def test_acceleration_preference_is_optional_and_still_subordinate_to_cap():
    for enabled in (False, True):
        tracker = Tracker(standard_accel=enabled)
        for i in range(30):
            cmd = tracker.spring_control(
                7.0, (0.0, 0.55), 0.05, 6.0, None, stamp=i * 0.05, forecast_x=120.0
            )
            assert cmd.throttle == 0.0 and cmd.brake
        assert bool(tracker.accel_delta) == enabled
