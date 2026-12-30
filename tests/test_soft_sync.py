from dataclasses import replace
from types import SimpleNamespace

import pytest

from apex.supervision import Mode, Supervisor
from apex.wheel import Wheel, WheelState
from scripts.replay_wheel import VirtualWheel

CONFIG = dict(allow_ffb=True, position_pulses=True, sync_on_arm=True, driver_override=True)


@pytest.mark.parametrize("start,end", [(74, -55), (-82, 25), (160, 0), (0, 110), (16, 16)])
@pytest.mark.parametrize(
    "event", ["follow", "brake", "L3", "F12", "expired", "intervention", "jam"]
)
def test_slew_before_tracking(start, end, event):
    dev = VirtualWheel()
    dev.sample.steering = start / 450.0
    now = 0.0
    log = []
    calls = []
    stop = False

    def step(q, effort):
        e = q - dev.sample.steering * 450
        assert abs(e) <= 8 and effort * e > 0 and abs(effort) <= 2400
        assert not dev.sample.buttons and now >= 2.4
        calls.append((now, effort))
        return True

    dev.position_step = step
    w = Wheel(
        CONFIG,
        log.append,
        lambda: log.append("L3"),
        backend=dev,
        clock=lambda: now,
        emergency=lambda: stop,
    )
    w._connected = True
    w._poll()
    assert not log
    for i in range(1, 2700):
        now = 0.005 * i
        dev.sample.buttons = 128 if 20 <= i < 400 else 0
        if i == 460:
            assert w.snapshot().synchronizing and not calls
        if i == 500:
            if event == "brake":
                dev.sample.brake = 0.1
            if event == "L3":
                dev.sample.buttons = 1 << 11
            if event == "F12":
                stop = True
            if event == "intervention":
                dev.sample.steering += (5 if start >= end else -5) / 450.0
        if event != "jam":
            for t, level in calls[-4:]:
                if 0.015 <= round(now - t, 4) < 0.065:
                    dev.sample.steering += level / 4000 / 10 / 450
        if event != "expired" or i < 500:
            w.heartbeat(end)
        w._poll()
        if log or w.snapshot().manual_steer:
            break
        if now > 2.7 and not w.snapshot().armed:
            break
        if (
            now > 2.7
            and not w.snapshot().synchronizing
            and abs(dev.sample.steering * 450 - end) < 1.65
        ):
            break
    if event == "follow" or (event == "jam" and start == end):
        assert not log and w.snapshot().armed and not w.snapshot().synchronizing
        assert abs(w.snapshot().steering_deg - end) <= 1.65
    elif event == "L3":
        assert log == ["Désengagement L3"] and not dev.armed and not w.snapshot().armed
    else:
        assert not dev.armed and not w.snapshot().armed
        assert (event == "intervention") == w.snapshot().manual_steer


def test_out_of_phase_engagement_does_not_inject_wheel_angle():
    w = WheelState(connected=True, steering_deg=-155.0)
    s = Supervisor(dict(wheel=CONFIG))
    s.engage()
    s.service(None, SimpleNamespace(snapshot=lambda: w))
    assert s.owned and not s.wait_follow
    s.mode = Mode.AUTO
    s.driver_inputs(replace(w, armed=True, synchronizing=True, target_deg=-155))
    assert s.manual_angle is None and not s.follow_ready and s.tracker.steering == 0
    s.driver_inputs(replace(w, armed=True))
    assert s.follow_ready


def test_offset_at_steering_limit_never_powers_while_near_stop():
    w = Wheel(CONFIG, backend=VirtualWheel(), emergency=lambda: False)
    assert w._can_start(100, -120)
    assert not w._can_start(-440, 0)
    assert not w._can_start(2, 450)
    assert not Wheel(dict(CONFIG, sync_on_arm=False))._can_start(100, -120)


def test_sweep_map_preserves_directions_and_only_paces_when_coupled():
    from apex.supervision import g29_slew

    assert g29_slew(-90, -35, smooth=True) > 39
    assert g29_slew(-150, -35, smooth=True) == 38
    assert g29_slew(-220, -35, smooth=True) == 33
    assert g29_slew(180, 35, smooth=True) == 35
    assert g29_slew(-110, 35, smooth=True) == 44
    assert g29_slew(-70, 35) > g29_slew(-70, -35) > g29_slew(-90, -35)
    assert g29_slew(-200, 35) == g29_slew(-100, 35)
    s = Supervisor(dict(wheel=dict(CONFIG, speed_map="g29_24"), wait_first=True))
    w = WheelState(connected=True, steering_deg=-70.0, target_deg=-70.0, demand_deg_s=30.0)
    s.engage()
    s.service(None, SimpleNamespace(snapshot=lambda: w))
    assert s.owned and s.wait_follow
    s.driver_inputs(replace(w, armed=True, synchronizing=True))
    assert not s.follow_ready
    s.driver_inputs(replace(w, armed=True))
    assert s.follow_ready and s.tracker.rate * s.steering_lock == pytest.approx(44.0)
    s.driver_inputs(replace(w, armed=True, target_deg=-65.0))
    assert s.tracker.rate * s.steering_lock < 18
    s.driver_inputs(w)
    assert s.tracker.rate == s.nominal_rate


def test_braked_prestart_repositioning_is_not_a_steering_request():
    dev = VirtualWheel()
    now = 0.0
    log = []
    w = Wheel(CONFIG, log.append, backend=dev, clock=lambda: now, emergency=lambda: False)
    w._connected = True
    w._poll()
    for i in range(1, 480):
        now = 0.005 * i
        dev.sample.steering = min(125, i) * 0.6 / 450
        dev.sample.buttons = 128 if i >= 40 else 0
        w.heartbeat(0.0, waiting=True)
        w._poll()
    assert not log and not dev.armed and not w.snapshot().manual_steer
    dev.sample.brake = 0.1
    now += 0.005
    w._poll()
    assert log == ["Frein G29"]
