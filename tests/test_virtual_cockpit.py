"""The synthetic L3 exists only inside the motor simulation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex.supervision import Mode, Supervisor
from apex.wheel import Observer, WheelState
from scripts.identify_g29 import Motor
from scripts.virtual_cockpit import MotorSimulation, VirtualCockpit, control_config


def observer_stub():
    return SimpleNamespace(
        _device=object.__new__(Observer),
        _allow=False,
        snapshot=Mock(return_value=WheelState(connected=True)),
    )


MOTOR = Motor(100.0, 50.0, 12.0, 0.1, 0.0, 0.010)


def test_device_has_no_fallback_to_physical_motor():
    obs = observer_stub()
    with pytest.raises(ValueError):
        control_config(dict(allow_ffb=True))
    with pytest.raises(ValueError):
        MotorSimulation(MOTOR, SimpleNamespace(_device=object(), _allow=False))
    obs._allow = True
    with pytest.raises(ValueError):
        MotorSimulation(MOTOR, obs)
    obs._allow = False
    dev = MotorSimulation(MOTOR, obs)
    obs.snapshot.return_value = WheelState(connected=True, interlock="F12")
    with pytest.raises(OSError):
        dev.read()


def test_delayed_virtual_response_attack_and_interruption():
    t = 0.0
    dev = MotorSimulation(MOTOR, observer_stub(), clock=lambda: t)
    dev.read()
    dev.arm()
    dev.position_step(5.0, 2300.0)
    assert dev.history[0] == (0.0, 220.0)
    t = 0.009
    assert dev.read().steering == 0.0
    t = 0.018
    assert dev.read().steering > 0.0
    dev.disarm()
    assert not dev.history and not dev.armed
    t = 0.35
    with pytest.raises(OSError):
        dev.read()


def test_virtual_edge_fires_once_only_on_simulated_device():
    observer = observer_stub()
    physical = {"engage_button": 11, "follow_deg_s": 240, "allow_ffb": False}
    cfg = control_config(physical)
    assert not physical["allow_ffb"]
    sup = Supervisor(dict(wheel=cfg))
    sim = VirtualCockpit(MOTOR, observer, cfg, sup)
    assert sim.device is sim.wheel._device and sim.device is not observer._device
    sim.wheel._connected = True
    sim.wheel._poll()

    def report(t):
        sim.publish(
            None, SimpleNamespace(t=t, speed=0.0), None, sup, sim.wheel.snapshot(), None, None
        )
        sim.wheel._poll()
        assert observer.snapshot().buttons == 0

    report(1.0)
    report(1.3)
    assert sim.device.sample.buttons and not sup.engage_requested.is_set()
    report(1.5)
    assert not sim.device.sample.buttons and sup.engage_requested.is_set()
    sup.engage_requested.clear()
    sup.mode = Mode.TAKEOVER
    report(2.0)
    assert sim.done.is_set() and not sup.engage_requested.is_set()


def test_late_poll_distinguishes_armed_gaps_from_idle_time():
    obs = observer_stub()
    cfg = control_config({"engage_button": 11, "follow_deg_s": 240, "allow_ffb": False})
    sim = VirtualCockpit(MOTOR, obs, cfg, Supervisor(dict(wheel=cfg)))
    w = sim.wheel
    w._connected = True
    w._poll(1.0)
    w._poll(1.012)
    first = w.snapshot()
    assert first.poll_count == first.poll_gaps == 1 and not first.effort_gaps
    assert first.poll_max_ms == pytest.approx(12.0)
    # Instrument the last completed update only. No button or output.
    w._armed = True
    w._pulse_t = 1.012
    w._poll(1.023)
    assert w.snapshot().effort_gaps == 1 and w.snapshot().poll_gaps == 2
    assert w.snapshot().poll_max_ms == pytest.approx(12.0)
    w._poll(1.034)
    assert w.snapshot().effort_gaps == 1
    assert sim.device.count == 0


def simulate_attack(angle, goal, gaps, *, jam=False, brake_at=None):
    """Use the identified G29 dynamics and inject missed DirectInput deadlines."""
    from apex.wheel import EFFECT_TTL, Wheel

    motor = Motor(62.58857, 828.27354, 5.30286, 0.89233, 70.97786, 0.010)
    now = area = level = 0.0
    cuts = []
    device = MotorSimulation(motor, observer_stub(), clock=lambda: now)
    w = Wheel(
        control_config(dict(follow_deg_s=240)),
        cuts.append,
        backend=device,
        clock=lambda: now,
        emergency=lambda: False,
    )
    w._connected = w._armed = device.armed = True
    device.sample.steering = angle / 450.0
    w._target = angle + max(-6.9, min(6.9, goal - angle))
    w._angle = w._motion_origin = w._arm_angle = angle
    w._motion_t = 0.0
    w._prev_time = -0.0045
    w._prev_buttons = 0
    w._max_motion = 20.0
    for i in range(120):
        if i:
            dt = gaps.get(i, 0.0045)
            now += dt
            area += min(EFFECT_TTL, dt) * abs(level)
        if jam:
            device.velocity = 0.0
            device.sample.steering = angle / 450.0
            device.last = now
        if brake_at is not None and now >= brake_at:
            device.sample.brake = 0.5
        w.heartbeat(goal)
        w._poll()
        state = w.snapshot()
        level = state.pulse_percent
        assert abs(level) <= 30.0
        if abs(state.raw_velocity_deg_s) <= 30.0:
            assert abs(level) <= 24.0
        if cuts:
            assert not state.armed and not device.armed
            break
    return state, cuts, now, area


@pytest.mark.parametrize("angle,goal", [(-13.91, -20.3), (7.42, 2.1), (6.56, 1.12)])
@pytest.mark.parametrize(
    "gaps", [{7: 0.014, 14: 0.014, 21: 0.014}, {11: 0.0317, 17: 0.014, 18: 0.012, 20: 0.015}]
)
@pytest.mark.parametrize("jam", [False, True])
def test_small_stationary_errors_never_load_the_motor_across_missed_polls(angle, goal, gaps, jam):
    # At rest a residual smaller than the servo lead does not trigger a
    # breakaway attempt. Count the scheduling gaps but never powered gaps.
    state, cuts, _, area = simulate_attack(angle, goal, gaps, jam=jam)
    assert state.armed and not cuts and state.poll_gaps == len(gaps)
    assert not state.effort_gaps and area == 0.0
    assert state.steering_deg == pytest.approx(angle)


@pytest.mark.parametrize(
    "angle,goal",
    [
        (-175.0, -242.0),
        (-13.91, -23.9),
        (7.42, -2.58),
        (175.0, 242.0),
        (-13.91, -21.0),
        (7.42, 0.3),
        (0.0, 7.0),
        (0.0, -7.0),
        (-200.73, 8.5),
    ],
)
@pytest.mark.parametrize(
    "gaps", [{7: 0.014, 14: 0.014, 21: 0.014}, {11: 0.0317, 17: 0.014, 18: 0.012, 20: 0.015}]
)
def test_interrupted_attack_recovers_without_masking_a_jammed_encoder(angle, goal, gaps):
    state, cuts, _, _ = simulate_attack(angle, goal, gaps)
    from apex.wheel import SERVO_LEAD

    assert state.armed and not cuts and state.poll_gaps == len(gaps)
    if abs(angle - goal) - SERVO_LEAD >= 1.0:
        assert state.effort_gaps == len(gaps)
        assert abs(state.steering_deg - goal) < abs(angle - goal) - 1.0
    else:
        # A tiny initial motion can already restore the allowed lead.
        # Subsequent idle gaps are not missed effort renewals.
        assert 0 < state.effort_gaps <= len(gaps)
        assert abs(state.steering_deg - goal) <= SERVO_LEAD
    jammed, cuts, end, area = simulate_attack(angle, goal, gaps, jam=True)
    assert jammed.effort_gaps == len(gaps) and not jammed.armed
    _, _, nominal, regular = simulate_attack(angle, goal, {}, jam=True)
    assert "immobile" in cuts[0] and end < 0.255
    assert 0.160 <= nominal < 0.165
    assert area <= regular


def test_repeated_expiry_is_bounded_and_stays_subordinate_to_brake_and_input_timeout():
    misses = {i: 0.013 for i in range(7, 95, 7)}
    _, cuts, end, _ = simulate_attack(-175.0, -242.0, misses)
    assert "discontinues" in cuts[0] and 0.25 <= end < 0.264
    _, cuts, end, _ = simulate_attack(-175.0, -242.0, misses, brake_at=0.17)
    assert cuts == ["Frein G29"] and end < 0.184
    _, cuts, end, _ = simulate_attack(-175.0, -242.0, {5: 0.037})
    assert "Délai" in cuts[0] and end < 0.060
