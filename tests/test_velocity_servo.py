"""Check the high-rate reference exclusively on a synthetic, unpowered backend."""

import math

import pytest

from apex.wheel import Wheel
from scripts.g29_bench import ARM, CONFIG, ProfileWheel, VelocityBenchWheel
from scripts.g29_bench import TestRun as Sequence
from scripts.replay_wheel import VirtualWheel

SERVO = dict(
    CONFIG,
    constant_pulses=False,
    position_pulses=True,
    smooth_force=True,
    velocity_servo=True,
    velocity_deg_s=160,
)


@pytest.mark.parametrize(
    "bad",
    [
        dict(velocity_servo=False),
        dict(velocity_deg_s=161),
        dict(smooth_force=False),
        dict(driver_override=False),
    ],
)
def test_servo_requires_explicit_mode_and_limit(bad):
    with pytest.raises(ValueError):
        Wheel(dict(SERVO, **bad), backend=VirtualWheel())


def test_standing_effort_under_load_has_a_separate_ceiling():
    from apex.wheel import smooth_level

    for sign in (-1, 1):
        v = smooth_level(
            6.9 * sign,
            0.0,
            30.0 * sign,
            2300 * sign,
            angle=172.0,
            rate=240.0,
            bench_velocity=True,
            requested=160 * sign,
        )
        assert 2050 < sign * v <= 2400


@pytest.mark.parametrize(
    "event", ["normal", "held", "brake", "button", "late", "opposed", "jam", "F12", "runaway"]
)
@pytest.mark.parametrize("gain", [0.13, 0.205])
@pytest.mark.parametrize("high_rate", [False, True])
def test_velocity_sequence(event, gain, high_rate):
    dev = VirtualWheel()
    seq = Sequence(velocity=True, high_rate=high_rate)
    if high_rate and event == "normal":
        dev.sample.steering = -176.0 / 450
    writes, log = [], []
    now = speed = 0.0

    def send(target, level):
        error = target - dev.sample.steering * 450
        assert dev.armed and now >= 4.25 and not dev.sample.buttons
        assert (
            1.05 < abs(error) <= 8
            and level * error > 0
            and abs(level) <= (3000 if high_rate else 2400)
        )
        old = writes[-1][1] if writes and now - writes[-1][0] < 0.010 else 0
        assert abs(level) <= abs(old) + 210
        writes.append((now, level))
        return True

    dev.position_step = send
    wheel = VelocityBenchWheel if high_rate else ProfileWheel
    w = wheel(
        dict(SERVO, velocity_deg_s=240 if high_rate else 160),
        log.append,
        backend=dev,
        clock=lambda: now,
        emergency=lambda: event == "F12" and now >= 5.0,
    )
    w._connected = True
    w._poll()
    for i in range(1, 20000):
        now = 0.005 * i
        dev.sample.buttons = ARM if 100 <= i < 450 or (event == "held" and i >= 100) else 0
        if i == 1000:
            if event == "brake":
                dev.sample.brake = 0.3
            if event == "button":
                dev.sample.buttons = 1 << 10
            if event == "late":
                now += 0.10
            if event == "opposed":
                dev.sample.steering -= 5 / 450
        level = writes[-1][1] if writes and now - writes[-1][0] < 0.010 else 0.0
        desired = math.copysign(max(0, abs(level) - 1540) * gain, level)
        speed += 0.16 * (desired - speed)
        if event == "runaway" and i >= 1000:
            speed = 330.0
        if event != "jam":
            dev.sample.steering += speed * 0.005 / 450
        w._poll()
        if log:
            seq.stop(log[-1])
        target = seq.step(w.snapshot(), now)
        if target is None:
            w.disarm()
        else:
            w.heartbeat(target, coast=seq.coast is not None, requested=seq.requested)
        if seq.done:
            break
    assert seq.done
    if event == "normal":
        assert "terminée" in seq.message, (seq.section, seq.message, w.samples[-1])
        assert abs(dev.sample.steering * 450) <= 4.5
        if high_rate:
            assert max(abs(level) for t, level in writes) > 2400
        assert max(abs(level) for t, level in writes) > 2050
        assert max(abs(s[3]) for s in w.samples) > 100.0
    else:
        assert now < 6 and "terminée" not in seq.message
        if event == "held":
            assert not writes
    w._poll(now + 0.005)
    assert not dev.armed


def test_passive_endpoint_replays_observed_motion_without_driver_or_power():
    from apex.wheel import WheelState

    seq = Sequence(high_rate=True)
    seq.section, seq.reference, seq.since = 1, 87.64, 0.0
    dev = VirtualWheel()
    dev.position_step = lambda *args: pytest.fail("unexpected renewal")
    w = VelocityBenchWheel(
        dict(SERVO, velocity_deg_s=240), backend=dev, clock=lambda: now, emergency=lambda: False
    )
    w._connected = w._armed = dev.armed = True
    w._target, w._angle, w._prev_time, w._speed = 87.64, 85.74, 0.0, 69.0
    for i, angle in enumerate(
        [
            86.02,
            86.7,
            86.91,
            87.18,
            87.45,
            87.61,
            87.82,
            88.08,
            88.24,
            88.35,
            88.52,
            88.61,
            88.71,
            88.79,
        ],
        1,
    ):
        now = 0.005 * i
        dev.sample.steering = angle / 450
        goal = seq.map_step(
            WheelState(steering_deg=angle, velocity_deg_s=w._speed), now + 0.6, 0.005
        )
        assert goal == 90 and seq.coast == 90
        w.heartbeat(goal, coast=True)
        w._poll()
        assert w.snapshot().armed and not w.snapshot().manual_steer


@pytest.mark.parametrize("timestamp,valid", [(17.671334, True), (17.661211, False)])
def test_bench_motion_uses_report_timestamp_even_with_repeated_reads(timestamp, valid):
    from apex.wheel import WheelState

    seq = Sequence(high_rate=True)
    seq.base = 0.0
    seq.section = 4
    seq.armed_at = 1.0
    seq.started = 2.0
    seq.reference = 73.15
    seq.since = 12.0
    seq.last = 78.368
    seq.prev_t = 17.666555
    seq.prev_sample = 17.657332
    s = WheelState(
        connected=True,
        armed=True,
        steering_deg=75.553,
        velocity_deg_s=-171.53,
        sample_time=timestamp,
    )
    assert (seq.step(s, 17.672316) is not None) == valid
