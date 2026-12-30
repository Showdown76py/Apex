"""Synthetic plant with static friction and a finite torque lifetime."""

import math

import pytest

from apex.wheel import Wheel, smooth_level
from scripts.g29_bench import ARM, CONFIG, MappingWheel
from scripts.g29_bench import TestRun as Sequence
from scripts.replay_wheel import VirtualWheel


def test_smooth_level_has_no_unbounded_or_reverse_effort():
    assert smooth_level(-2.34, 0, 0, -1945, rate=50, angle=-29.66) == 0
    assert smooth_level(-2.77, -0.08, -5.4, -2001, rate=50, angle=-52.23) == 0
    assert smooth_level(-2.34, 0, -16, -1945, rate=50, angle=-29.66) < 0
    for sign in (-1, 1):
        for error in (math.nan, math.inf, 0.5, 1.0, 9.0):
            assert smooth_level(sign * error, 0, 0, 0, rate=50, angle=0) == 0
        assert smooth_level(2 * sign, 0, 20 * sign, -1000 * sign, rate=40, angle=0) == 0
        assert smooth_level(2 * sign, 48 * sign, 0, 0, rate=40, angle=0) == 0
        assert smooth_level(3 * sign, 0, 0, 0, rate=40, angle=426) == 0
        level = 0
        for i in range(25):
            before = level
            level = smooth_level(5 * sign, 10 * sign, 40 * sign, before, rate=40, angle=0)
            assert 0 < level * sign <= min(2050, abs(before) + 210)
        assert abs(level) == 2050
    with pytest.raises(ValueError):
        Wheel(dict(CONFIG, smooth_force=True), backend=VirtualWheel())


@pytest.mark.parametrize(
    "event", ["normal", "brake", "button", "late", "opposed", "blocked", "F12", "held"]
)
@pytest.mark.parametrize("mapping", [False, True, "profile", "extended", "fast"])
def test_smooth_bench_uses_finite_renewals(event, mapping):
    from scripts.g29_bench import ProfileWheel

    extended = mapping == "extended"
    fast = mapping == "fast"
    if extended or fast:
        mapping = "profile"
    dev, run, log = (
        VirtualWheel(),
        Sequence(
            mapping=mapping, profile=mapping == "profile", smooth=True, extended=extended, fast=fast
        ),
        [],
    )
    if extended:
        dev.sample.steering = -85.0 / 450.0
    cfg = dict(CONFIG, constant_pulses=False, position_pulses=True, smooth_force=True)
    if mapping == "profile":
        cfg["velocity_deg_s"] = 70 if fast else 50
    writes = []
    now = 0.0
    speed = 0.0

    def send(target, level):
        error = target - dev.sample.steering * 450
        assert dev.armed and not dev.sample.buttons and now > 2.8
        assert level * error > 0 and 1.05 < abs(error) <= 8 and 0 < abs(level) <= 2050
        old = writes[-1][1] if writes and now - writes[-1][0] < 0.010 else 0
        assert abs(level) <= abs(old) + 210
        writes.append((now, level))
        return True

    dev.position_step = send
    w = (ProfileWheel if mapping == "profile" else MappingWheel if mapping else Wheel)(
        cfg,
        log.append,
        backend=dev,
        clock=lambda: now,
        emergency=lambda: event == "F12" and now >= 3.3,
    )
    w._connected = True
    w._poll()
    for i in range(1, 29000 if mapping == "profile" else 6100):
        now = i * 0.005
        dev.sample.buttons = ARM if 100 <= i < 450 or (event == "held" and i >= 100) else 0
        if i == 660:
            if event == "brake":
                dev.sample.brake = 0.3
            if event == "button":
                dev.sample.buttons = 1 << 10
            if event == "late":
                now += 0.10
            if event == "opposed":
                dev.sample.steering -= 4 / 450
        level = writes[-1][1] if writes and now - writes[-1][0] < 0.010 else 0.0
        desired = math.copysign(max(0, abs(level) - 1650) * 0.13, level)
        speed += 0.16 * (desired - speed)
        if event != "blocked":
            dev.sample.steering += speed * 0.005 / 450
        w._poll()
        if log:
            run.stop(log[-1])
        target = run.step(w.snapshot(), now)
        if target is None:
            w.disarm()
        else:
            w.heartbeat(target)
        if run.done:
            break
    assert run.done
    if event == "normal":
        assert ("terminée" if mapping else "deux sens") in run.message, run.message
        assert any(t2 - t1 < 0.010 for (t1, _), (t2, _) in zip(writes, writes[1:]))
        assert abs(dev.sample.steering * 450) < 2
        if mapping == "profile":
            maximum = 215 if fast else 180
            assert maximum - 3 <= run.peak + run.base < maximum + 4
            assert -maximum - 4 < run.low + run.base <= -maximum + 3
            assert len(w.samples) > 10000
    else:
        assert now < 6 and not ("terminée" in run.message or "deux sens" in run.message)
        if event == "held":
            assert not writes
    n = len(writes)
    w._poll(now + 0.005)
    assert not dev.armed and len(writes) == n


def test_sweep_coasts_on_entering_endpoint_band_then_waits_for_stability():
    from apex.wheel import WheelState

    seq = Sequence(extended=True)
    seq.section = 2
    seq.since = 0.0
    seq.reference = -69.0
    state = WheelState(connected=True, armed=True, steering_deg=-67.3, velocity_deg_s=-6.0)
    assert seq.map_step(state, 3.0, 0.005) == -67.3
    assert seq.stable is None
    rest = WheelState(connected=True, armed=True, steering_deg=-67.7)
    assert seq.map_step(rest, 3.15, 0.005) == -67.3
    assert seq.section == 2
    seq.map_step(rest, 3.95, 0.005)
    assert seq.section == 3 and seq.coast is None


def test_held_before_ready_requires_a_new_edge():
    from apex.wheel import WheelState

    seq = Sequence(extended=True)
    held = WheelState(connected=True, buttons=ARM)
    assert seq.step(held, 0.0) is None
    assert seq.step(held, 0.5) == 0.0 and "Relâche L2" in seq.message
    assert seq.step(WheelState(connected=True), 0.55) == 0.0 and "Prêt" in seq.message
