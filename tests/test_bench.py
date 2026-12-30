from dataclasses import replace

import pytest

from apex.wheel import Wheel, WheelState
from scripts.g29_bench import ARM, CONFIG, MappingWheel, SweepWheel
from scripts.g29_bench import TestRun as Sequence
from scripts.replay_wheel import VirtualWheel


@pytest.mark.parametrize("event", ["normal", "brake", "stuck", "inverse", "fresh", "release"])
def test_one_shot_with_virtual_plant_only(event):
    run, dev, log = Sequence(), VirtualWheel(), []
    if event == "stuck":
        dev.pulse = lambda value, limit: dev.pulses.append(value)
    now = 0.0
    w = Wheel(
        CONFIG,
        log.append,
        lambda: log.append("L3"),
        backend=dev,
        clock=lambda: now,
        emergency=lambda: False,
    )
    w._connected = True
    w._poll()
    for i in range(1, 1820):
        now = i * 0.005
        dev.sample.buttons = ARM if 100 <= i < (300 if event == "release" else 450) else 0
        if i == 640:
            if event == "brake":
                dev.sample.brake = 0.3
            if event == "inverse":
                dev.sample.steering = -1 / 450
            if event == "fresh":
                now += 0.1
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
    w.disarm()
    w._poll(now + 0.005)
    assert not dev.armed and not w.snapshot().armed
    if event == "normal":
        assert run.done and "deux sens" in run.message and run.peak > 4 and run.low < -4
    elif event == "release":
        assert not dev.pulses and not run.done
    else:
        assert run.done and "deux sens" not in run.message and now < 4.2
        if event == "stuck":
            assert "Aucun mouvement" in run.message
    assert all(abs(pulse) <= 0.04 + 0.013 for pulse in dev.pulses)


def test_refuse_initial_sentinel_and_no_auto_arm_after_cut():
    run = Sequence()
    s = WheelState(connected=True, throttle=0.5, brake=0.5)
    assert run.step(s, 0.0) is None
    s = replace(s, throttle=0.0, brake=0.0, armed=True)
    assert run.step(s, 1.0) == 0.0
    assert run.step(replace(s, armed=False), 1.01) is None and run.done
    assert run.step(s, 1.02) is None


@pytest.mark.parametrize("event", ["smallest_motion", "blocked", "brake", "early_cut"])
def test_threshold_does_not_repeat_or_overshoot(event):
    from types import SimpleNamespace

    probe = SimpleNamespace(level=0, sent=0, finished=False)
    run = Sequence(probe)
    s = WheelState(connected=True, armed=True, buttons=ARM)
    assert run.step(s, 0.0) == 0.0
    s = replace(s, buttons=0)
    levels = []
    for i in range(1, 1000):
        if i == 200:
            if event == "smallest_motion":
                s = replace(s, steering_deg=0.0137)
            if event == "brake":
                s = replace(s, brake=0.3)
            if event == "early_cut":
                probe.finished = True
        out = run.step(s, i * 0.005)
        if run.done:
            assert out is None and not probe.level
            break
        probe.sent = probe.level
        levels.append(probe.sent)
    assert run.done
    assert levels == sorted(levels) and min(levels) == 0
    assert max(levels) == (30 if event == "blocked" else 3)
    assert run.step(s, 3.1) is None and not probe.level


@pytest.mark.parametrize("event", ["normal", "brake", "early", "button", "moving"])
def test_isolated_single_pulse_requires_release_and_never_repeats(event):
    from types import SimpleNamespace

    from scripts.g29_bench import ThresholdDevice

    calls = []
    probe = ThresholdDevice(True)
    probe.dll = SimpleNamespace(g29_single_test=lambda dev: calls.append(i) or 0)
    probe.feedback = lambda: (10000, 80, 1, 0)
    run = Sequence(probe)
    s = WheelState(connected=True, armed=True, buttons=ARM)
    for i in range(720):
        if i == 200:
            s = replace(s, buttons=0)
        if i == 580:
            if event == "brake":
                s = replace(s, brake=0.3)
            if event == "early":
                s = replace(s, steering_deg=0.014)
            if event == "button":
                s = replace(s, buttons=ARM)
        if i == 602 and event == "moving":
            s = replace(s, steering_deg=0.014)
        run.step(s, 0.005 * i)
        probe.pulse(0, 0.04)
    assert run.done
    assert calls == ([600] if event in ("normal", "moving") else [])
    assert probe.level == 0


@pytest.mark.parametrize(
    "mapping,start",
    [(False, 0.0), (True, 0.0), (True, -40.8), (True, 42.0), ("sweep", 0.0), ("sweep", -97.42)],
)
@pytest.mark.parametrize("event", ["normal", "brake", "freeze", "wrong_way", "held", "late"])
def test_position_with_delayed_virtual_response(event, mapping, start):
    dev, run, log = VirtualWheel(), Sequence(mapping=mapping, sweep=mapping == "sweep"), []
    cfg = dict(CONFIG, position_pulses=True, constant_pulses=False)
    if mapping == "sweep":
        cfg["velocity_deg_s"] = 50
    calls = []

    def command(target, level):
        assert abs(level) <= 2400 and level * (target - dev.sample.steering * 450) > 0
        assert abs(target - dev.sample.steering * 450) <= 8
        if calls and now - calls[-1][0] < 0.024:
            assert abs(target - dev.sample.steering * 450) >= 1 and mapping
        assert not dev.sample.buttons and dev.sample.brake == 0.0
        calls.append((now, level))
        return True

    dev.position_step = command
    now = 0.0
    dev.sample.steering = start / 450
    w = (SweepWheel if mapping == "sweep" else MappingWheel if mapping else Wheel)(
        cfg, log.append, backend=dev, clock=lambda: now, emergency=lambda: False
    )
    w._connected = True
    w._poll()
    for i in range(1, 6500 if mapping else 1820):
        now = i * 0.005
        dev.sample.buttons = ARM if 100 <= i < 450 or (event == "held" and i >= 100) else 0
        if i == 640 and event == "brake":
            dev.sample.brake = 0.3
        if i == 640 and event == "late":
            now += 0.10
        if event != "freeze":
            for t, level in calls[-4:]:
                if 0.015 <= round(now - t, 4) < 0.065:
                    dev.sample.steering += (
                        (-1 if event == "wrong_way" else 1) * level / 4000 / 10 / 450
                    )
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
    assert all(
        t2 - t1 >= (0.016 if mapping else 0.024) for (t1, _), (t2, _) in zip(calls, calls[1:])
    )
    if event == "normal":
        if mapping:
            minimum = 97 if mapping == "sweep" else 40
            assert (
                run.peak + start > minimum
                and run.low + start < -minimum
                and "terminée" in run.message
            ), run.message
            assert abs(w.snapshot().steering_deg) <= 1.65
            if abs(start) > 8:
                assert calls[0][1] * start < 0
        else:
            assert run.peak > 4 and run.low < -4 and "deux sens" in run.message
    else:
        assert "deux sens" not in run.message
        if event == "held":
            assert not calls
    count = len(calls)
    w._poll(now + 0.005)
    assert len(calls) == count and not dev.armed


def test_predict_motion_without_driving_away_from_reference():
    from apex.wheel import position_level, pulse_spacing

    assert position_level(-2.58, 0.0, 0.0, angle=-97.42) == 0
    assert position_level(-2.58, 0.0, -25.0, angle=-97.42) < 0
    assert pulse_spacing(-2.7, -18.0, -30.0, -70.0) == 0.016
    for sign in (-1, 1):
        assert position_level(sign * 0.74, 0, 0) == 0
        assert position_level(sign * 1.05, 0, 0) == 0
        assert position_level(sign * 1.21, 0, 0) == 0
        assert position_level(sign * 1.21, 0, sign * 20) * sign > 0
        assert position_level(sign * 1, sign * 25) == 0
        assert position_level(sign * 1.5, sign * 25, sign * 30) * sign > 0
        assert position_level(sign * 8.01, 0, sign * 30) == 0
        assert position_level(sign * 6, sign * 43, sign * 30) == 0
        assert pulse_spacing(sign * 4, sign * 3, sign * 30) == 0.016
        assert pulse_spacing(sign * 4, sign * 3, -sign * 30) == 0.024


@pytest.mark.parametrize("event", ["rest", "blocked", "recenter", "unreadable"])
def test_position_silent_at_rest_and_cuts_on_block_or_driver_spring(event):
    dev, calls, log = VirtualWheel(), [], []
    center = 0
    dev.feedback = lambda: (10000, 80, 1, center)
    dev.position_step = lambda q, effort: not calls.append((now, effort))
    cfg = dict(CONFIG, constant_pulses=False, position_pulses=True)
    now = 0.0
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: now, emergency=lambda: False)
    w._connected = True
    w._poll()
    for i in range(1, 440):
        now = 0.005 * i
        dev.sample.buttons = ARM if 10 <= i < 400 else 0
        w.heartbeat(0.0)
        w._poll()
    assert w.snapshot().armed and w.snapshot().autocenter == 0 and not calls
    if event in ("recenter", "unreadable"):
        center = 1 if event == "recenter" else -1
        with pytest.raises(OSError, match="Rappel"):
            for i in range(440, 505):
                now = 0.005 * i
                w.heartbeat(0.0)
                w._poll()
        assert not calls
        return
    for i in range(440, 1240):
        now = 0.005 * i
        w.heartbeat(0.74 if event == "rest" else 2.0)
        w._poll()
        if log:
            break
    if event == "blocked":
        assert log and not dev.armed and 0 < len(calls) <= 8 and calls[-1][0] - calls[0][0] < 0.16
    else:
        assert not calls and not log
