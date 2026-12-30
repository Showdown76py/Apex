"""Controller comfort measurements and isolation from vehicle safety paths."""

import numpy as np
import pytest

from apex.control import Tracker
from scripts.audit_smoothness import stats, windows


def city(**kwargs):
    return Tracker(
        steering_rate=240.0 / 510.0,
        steering_smoothing_s=0.05,
        throttle_smoothing_s=0.1,
        separate_hold=True,
        **kwargs,
    )


@pytest.mark.parametrize("key", ["steering_smoothing_s", "throttle_smoothing_s"])
@pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf")])
def test_bad_constants(key, bad):
    with pytest.raises(ValueError):
        Tracker(**{key: bad})


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_steering_full_sustained_rate_with_jitter(sign):
    t = city()
    t.steering = 0.4 * sign
    rates = []
    for i, dt in enumerate([0.017, 0.015, 0.008, 0.035, 0.01] * 80):
        before = t.steering
        t.steering = t._steering_command(-sign, dt)
        rates.append(abs(t.steering - before) * 510.0 / dt)
        assert not (t.steering - before) * sign > 0
        assert abs(t._steering_reference - t.steering) <= 0.05 * t.rate + 1.0e-9
        assert abs(t.steering) <= 1.0
    assert 239.9 <= max(rates) < 240.001
    assert t.steering == pytest.approx(-sign, abs=0.0002)
    t.reset()
    assert t._steering_reference is None
    assert t._steering_command(0.0, 0.015) == 0.0


def test_ramp_and_throttle_noise_at_model_frequency():
    t = city()
    before = []
    after = []
    gas = []
    out = []
    for i in range(400):
        value = 1.0 if i % 10 < 5 else -1.0
        t.steering = t._steering_command(value * 0.012, 0.01)
        t.pedal = t._pedal_command(0.3 + value * 0.03, 0.01, False, False)
        if i > 80:
            before.append(0.012 * value)
            after.append(t.steering)
            gas.append(0.3 + value * 0.03)
            out.append(t.pedal)
    assert np.std(after) < np.std(before) * 0.5
    assert np.std(out) < np.std(gas) * 0.3
    assert np.mean(out) == pytest.approx(0.3, abs=0.002)


@pytest.mark.parametrize("event", ["emergency", "stop", "hold", "speed", "brake", "release"])
def test_no_residual_gas_at_transitions(event):
    t = city()
    for _ in range(40):
        cmd = t.spring_control(5.0, (1.0, 0.0), 0.02, 36.0, None, start=1.6)
    assert cmd.throttle > 0.3
    if event == "emergency":
        cmd = t.spring_control(5.0, (0.0, 1.6), 0.02, 36.0, 0.25)
        assert cmd.brake == 1.0
    elif event == "stop":
        cmd = t.stop(0.02, "test")
        assert cmd.brake > 0.0
    elif event == "hold":
        cmd = t.spring_control(0.02, (0.0, -0.1), 0.02, 36.0, None)
        assert cmd.brake >= 0.28
    elif event == "speed":
        cmd = t.spring_control(5.0, (0.0, 0.5), 0.02, 4.0, None)
        assert cmd.brake > 0.0
    elif event == "brake":
        cmd = t.spring_control(5.0, (0.0, -2.0), 0.02, 36.0, None)
        assert cmd.brake > 0.0
    else:
        cmd = t.spring_control(5.0, (0.0, 0.0), 0.02, 36.0, None)
    assert cmd.throttle == 0.0


def test_driver_nudge_not_filtered_or_kept_after_release():
    t = city()
    ref = Tracker()
    for _ in range(80):
        x, y = [q.spring_control(5.0, (0.0, 0.18), 0.01, 36.0, None, start=1.4) for q in (t, ref)]
        assert x.throttle == y.throttle
    result = t.spring_control(5.0, (0.0, 0.18), 0.01, 36.0, None)
    assert result.throttle == pytest.approx(t.acceleration / 4.5 + 0.035)


def test_reference_does_not_accumulate_while_stopped():
    t = city()
    for _ in range(20):
        t.spring_control(4.0, (2.0, 0.1), 0.02, 30.0, None)
    angle = t.steering
    t.spring_control(0.0, (0.0, -1.0), 0.01, 30.0, None)
    assert t._steering_reference is None
    assert t.steering == angle
    assert t._steering_command(angle, 0.015) == angle


def test_reversal_metric_ignores_full_speed_ramps():
    t = np.arange(60) * 0.025
    steady = windows(t, t * 240.0)
    assert np.max(steady[:, 4]) == pytest.approx(0.0)
    assert np.max(steady[:, 2]) == pytest.approx(240.0)
    assert np.max(steady[:, 3]) < 1.0e-8
    back = windows(t, abs(t - 0.8) * 240.0)
    assert np.max(back[:, 4]) == pytest.approx(24.0)
    assert stats([], 1) is None


def test_rim_uses_sample_clock_and_excludes_gaps():
    a = np.zeros((100, 9))
    a[:, 0] = np.arange(100) * 0.018
    a[:, 8] = np.arange(100) * 0.027
    a[:, 3] = a[:, 8] * 75.0
    a[38:, 8] += 0.25
    a[38:, 3] += 20.0
    result = stats([a], 3)
    assert result["rate_max"] == pytest.approx(75.0)
    assert result["change_rms"] == 0.0
