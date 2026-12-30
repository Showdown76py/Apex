"""Controller diagnostics only. No driver, device access or wall clock."""

from math import sin

import numpy as np
import pytest

from scripts.audit_follow70 import virtual
from scripts.identify_g29 import Motor, average_torque, effective, estimate, moving, validate

MOTOR = Motor(63.0, 825.0, 5.3, 0.89, 70.0, 0.010)


def test_driver_ramp_and_ttl_are_integrated_on_irregular_samples():
    t = np.array([0.0, 0.004, 0.009, 0.014, 0.026, 0.05])
    level = np.array([0.0, 30.0, 30.0, 30.0, 30.0, 0.0])
    s, until, effort = effective(t, level)
    assert effort == pytest.approx([2.2, 4.4, 6.6, 2.2])
    assert until == pytest.approx([0.009, 0.014, 0.024, 0.036])
    integrate = average_torque((t, np.zeros_like(t), level))
    assert integrate(np.array([0.0, 0.003, 0.009, 0.025, 0.05])) == pytest.approx(
        [0.0, 0.0, 0.011, 0.099, 0.121]
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_passive_rim_loses_energy_then_settles_without_reversing(side):
    x, v = 120.0 * side, 164.0 * side
    for _ in range(110):
        x1, v1 = MOTOR.advance(x, v, 0.0, 0.005)
        assert 0.0 <= side * v1 <= side * v
        assert (x1 - x) * side >= 0.0
        x, v = x1, v1
    assert v == 0.0
    assert 126.0 < x * side < 141.0


def test_insufficient_excitation_cannot_define_a_drive_profile():
    with pytest.raises(ValueError):
        estimate(np.zeros((250, 6)), 0.010)
    with pytest.raises(ValueError):
        effective(np.arange(20), np.zeros(20))


def test_measurement_initialization_excludes_stationary_intervals():
    t = np.arange(0.0, 2.0, 0.005)
    data = t, np.zeros_like(t), np.full_like(t, 4.0)
    assert not len(moving(data, delay=0.010))
    assert validate(data, MOTOR) == {"n": 0}


@pytest.mark.parametrize("side", [-1, 1])
def test_inertial_virtual_wheel_stays_armed_during_reversals(side):
    samples = [(i * 0.015, side * 100.0 * sin(1.3 * i * 0.015)) for i in range(550)]
    result = virtual(samples, motor=MOTOR)
    assert not result["reason"]
    assert result["armed"] and result["packets"] > 0
    assert result["end"] == pytest.approx(samples[-1][0], abs=0.006)
    assert 90.0 < result["peak"] < 260.0
    assert result["median"] < 9.0
