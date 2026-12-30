import threading
import time
from types import SimpleNamespace

import pytest

from apex.wheel import Wheel
from scripts.replay_wheel import VirtualWheel, load_drive, replay


def fixture(allow=True, override=True, driver=False):
    log = []
    dev = VirtualWheel()
    wheel = Wheel(
        dict(allow_ffb=allow, accelerator_override=override, driver_override=driver),
        log.append,
        lambda: log.append("auto"),
        backend=dev,
        emergency=lambda: False,
    )
    wheel._connected = True
    wheel._poll(0.0)
    return wheel, dev, log


def tick(wheel, t, target=0):
    wheel._request = t, target
    wheel._poll(t)


def arm(wheel, dev):
    dev.sample.buttons = 1 << 7
    for i in range(1, 320):
        tick(wheel, 0.005 * i)
    dev.sample.buttons = 0


def test_arming_requires_opt_in_and_new_long_hold():
    w, d, log = fixture(False)
    arm(w, d)
    assert not d.armed and not d.pulses
    w, d, log = fixture()
    d.sample.buttons = 1 << 7
    w._poll(0.001)  # button already held before tracking
    arm(w, d)
    assert not d.armed and not d.pulses
    d.sample.buttons = 0
    tick(w, 1.6)
    d.sample.buttons = 1 << 7
    for i in range(321, 621):
        tick(w, i * 0.005)
    assert not d.armed
    tick(w, 3.11)
    tick(w, 3.115)
    assert not d.pulses
    tick(w, 3.12)
    tick(w, 3.125)
    assert d.armed and d.pulses


@pytest.mark.parametrize("powered", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_temporary_driver_steering_cuts_forces_until_new_l2_press(powered, sign):
    w, d, log = fixture(allow=powered, driver=True)
    if powered:
        arm(w, d)
        assert w.snapshot().armed
    before = len(d.pulses)
    start = w._prev_time
    d.sample.steering = sign * 5 / 450
    tick(w, start + 0.005)
    assert w.snapshot().manual_steer and not w.snapshot().armed
    assert not d.armed and len(d.pulses) == before and not log
    d.sample.buttons = 1 << 7
    d.sample.steering = sign * 15 / 450
    for i in range(2, 90):
        tick(w, start + i * 0.005)
        assert w.snapshot().manual_steer
    d.sample.steering = 0.0
    for i in range(90, 130):
        tick(w, start + i * 0.005)
        assert w.snapshot().manual_steer
    for i in range(130, 500):
        tick(w, start + i * 0.005)
    assert not w.snapshot().manual_steer and not w.snapshot().armed
    assert len(d.pulses) == before and not log
    if powered:
        d.sample.buttons = 0
        tick(w, start + 2.50)
        d.sample.buttons = 1 << 7
        for i in range(501, 820):
            tick(w, start + i * 0.005)
        assert w.snapshot().armed and len(d.pulses) > before


def test_manual_steering_matches_nonzero_target_then_requires_new_movement():
    w, d, log = fixture(allow=False, driver=True)
    for i in range(1, 25):
        d.sample.steering = i * 0.5 / 450
        tick(w, i * 0.005, 12)
    assert w.snapshot().manual_steer
    for i in range(25, 125):
        tick(w, i * 0.005, 12)
    assert not w.snapshot().manual_steer and not log
    for i in range(125, 225):
        tick(w, i * 0.005, -20)
    assert not w.snapshot().manual_steer and not log
    d.sample.steering = 7 / 450
    tick(w, 1.125, -20)
    assert w.snapshot().manual_steer and not log


@pytest.mark.parametrize("event", ["brake", "cancel", "f12", "expiry", "stall", "jump"])
def test_manual_override_keeps_emergency_revoke_and_watchdog(event):
    w, d, log = fixture(driver=True)
    arm(w, d)
    d.sample.steering = 5 / 450
    tick(w, 1.6)
    assert w.snapshot().manual_steer and not d.armed
    if event == "brake":
        d.sample.brake = 0.07
    elif event == "cancel":
        d.sample.buttons = 1 << 10
    elif event == "f12":
        w._emergency = lambda: True
    elif event == "expiry":
        w._request = 1.4, 0
    elif event == "jump":
        d.sample.steering = -1.0
    w._poll(1.64 if event == "stall" else 1.605)
    assert len(log) == 1 and w.snapshot().interlock and not w.snapshot().manual_steer
    assert not d.armed and w._request is None


@pytest.mark.parametrize("event", ["model_jump", "stalled_rim", "sensor_jump", "late_hand"])
def test_driver_mode_rejects_nonhuman_tracking_errors(event):
    w, d, log = fixture(driver=True)
    arm(w, d)
    if event == "model_jump":
        tick(w, 1.6, 25.0)
    elif event == "sensor_jump":
        d.sample.steering = 100 / 450
        tick(w, 1.6)
    elif event == "late_hand":
        d.sample.steering = 5 / 450
        tick(w, 1.64)
    else:
        d.pulse = lambda value, limit: None
        for i in range(320, 365):
            tick(w, i * 0.005, (i - 319) * 0.2)
            if not d.armed:
                break
    assert len(log) == 1 and not d.armed and not w.snapshot().manual_steer


def test_driver_mode_preserves_throttle_and_l3_edges():
    w, d, log = fixture(driver=True)
    arm(w, d)
    d.sample.throttle = 0.95
    d.sample.buttons = 1 << 11
    tick(w, 1.60)
    assert w.snapshot().throttle == 0.95 and w.snapshot().armed and log == ["auto"]
    tick(w, 1.605)
    d.sample.buttons = 0
    d.sample.steering = 5 / 450
    tick(w, 1.610)
    d.sample.buttons = 1 << 11
    tick(w, 1.615)
    assert w.snapshot().manual_steer and log == ["auto", "auto"]
    w.disarm()
    w._poll(1.620)
    assert not w.snapshot().manual_steer and not d.armed


@pytest.mark.parametrize("moved_before_stop", [False, True])
def test_optional_motor_stalled_rim_is_not_a_steering_input(moved_before_stop):
    w, d, log = fixture(driver=True)
    w._optional_motor = True
    d.pulse = lambda value, limit: d.pulses.append(value)
    arm(w, d)
    if moved_before_stop:
        for i in range(320, 400):
            d.sample.steering = min(1.0, (i - 320) * 0.1) / 450
            tick(w, i * 0.005, 2.0)
    start = 400 if moved_before_stop else 320
    for i in range(start, 520):
        tick(w, i * 0.005, 4.0)
    assert w.snapshot().armed and not w.snapshot().tracking_seen
    assert 4 < w.snapshot().spring_deg <= 18
    assert max(abs(x - y) * 450 for x, y in zip(d.pulses, d.pulses[1:])) <= 0.200001
    for i in range(520, 590):
        tick(w, i * 0.005, min(12.0, 4.0 + (i - 520) * 0.18))
    assert not d.armed and not log and not w.snapshot().manual_steer
    assert "immobile" in w.snapshot().tracking_notice
    n = len(d.pulses)
    for i in range(590, 650):
        tick(w, i * 0.005)
    assert len(d.pulses) == n
    d.sample.brake = 0.15
    tick(w, 3.25)
    assert log == ["Frein G29"]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_optional_motor_tracks_both_directions_on_virtual_device(sign):
    w, d, log = fixture(driver=True)
    w._optional_motor = True
    arm(w, d)
    for i in range(320, 800):
        tick(w, i * 0.005, sign * min(55.0, (i - 319) * 0.16))
    assert w.snapshot().armed and w.snapshot().tracking_seen
    assert abs(w.snapshot().steering_deg - sign * 55) < 1 and not log
    assert max(abs(x - y) * 450 for x, y in zip(d.pulses, d.pulses[1:])) <= 0.200001


@pytest.mark.parametrize("first_done", [False, True])
def test_driver_mode_l3_is_seen_while_acquiring_a_silent_effect(first_done):
    w, d, log = fixture(driver=True)
    d.sample.buttons = 1 << 7
    for i in range(1, 320):
        tick(w, i * 0.005)
        if d.armed:
            break
    assert d.armed and not d.pulses
    if first_done:
        i += 1
        w._poll(i * 0.005)
    d.sample.buttons |= 1 << 11
    w._poll((i + 1) * 0.005)
    assert log == ["auto"] and not d.armed and not d.pulses


def test_driver_override_does_not_authorize_steering_without_tracking():
    w, d, log = fixture(driver=True, allow=False)
    for i in range(1, 21):
        d.sample.steering = i * 0.5 / 450
        w._poll(i * 0.005)
    assert not w.snapshot().manual_steer and log == ["G29 décentré · recentrer avant activation"]


@pytest.mark.parametrize("cut", [False, True])
def test_slow_acquisition_waits_for_new_commands_without_motor(cut):
    w, d, log = fixture()
    d.sample.buttons = 1 << 7
    i = 0
    while not d.armed and i < 320:
        i += 1
        tick(w, i * 0.005)
    assert d.armed and not d.pulses and not w.snapshot().armed
    now = i * 0.005 + 0.085
    w._poll(now)
    w._poll(now + 0.005)
    assert not d.pulses and not w.snapshot().armed
    if cut:
        d.sample.brake = 0.07
    tick(w, now + 0.010)
    assert bool(d.pulses) == (not cut)
    assert log == (["Frein G29"] if cut else [])


def test_arming_requires_continuous_sampling():
    w, d, _ = fixture()
    d.sample.buttons = 1 << 7
    tick(w, 0.005)
    tick(w, 1.6)
    for i in range(321, 640):
        tick(w, i * 0.005)
    assert not d.armed and not d.pulses


def test_disarm_survives_new_heartbeat_between_polls():
    w, d, _ = fixture()
    arm(w, d)
    before = len(d.pulses)
    w.disarm()
    tick(w, 1.6)
    assert not d.armed and not w.snapshot().armed and len(d.pulses) == before


def test_stalled_motor_or_hand_on_rim_releases_at_eight_degrees():
    w, d, log = fixture()
    arm(w, d)
    d.pulse = lambda value, limit: d.pulses.append(value)  # a blocked virtual wheel
    for i in range(320, 365):
        tick(w, i * 0.005, (i - 319) * 0.2)
        if not d.armed:
            break
    assert 8 <= w.snapshot().target_deg <= 8.21
    assert not d.armed and len(log) == 1


def test_suspend_rejects_heartbeats_and_requires_a_new_long_hold():
    w, d, log = fixture()
    arm(w, d)
    before = len(d.pulses)
    d.sample.buttons = 1 << 7
    w.suspend()
    w.suspend()
    w._poll(1.6)
    assert w.snapshot().suspended and not w.snapshot().armed and not d.armed
    w.heartbeat(4.0)
    assert w._request is None
    w._poll(5.0)
    w.resume()
    w.resume()
    for i in range(1001, 1351):
        tick(w, i * 0.005)
    assert not w.snapshot().suspended and not d.armed
    assert len(d.pulses) == before and not log
    d.sample.buttons = 0
    tick(w, 6.755)
    d.sample.buttons = 1 << 7
    for i in range(1352, 1660):
        tick(w, i * 0.005)
    assert d.armed and len(d.pulses) > before
    w._poll(8.44)
    assert not d.armed and "Délai" in log[-1]


def test_manual_inputs_remain_active_during_suspension():
    w, d, log = fixture()
    arm(w, d)
    w.suspend()
    d.sample.brake = 0.15
    w._poll(1.6)
    assert log == ["Frein G29"] and not d.armed


def test_thread_confirms_suspension_before_return():
    d = VirtualWheel()
    with Wheel({"allow_ffb": True}, backend=d, emergency=lambda: False) as w:
        w.suspend()
        assert w.snapshot().suspended and w._quiet.is_set() and not d.armed


def test_stuck_read_revokes_even_when_forces_disabled():
    d = VirtualWheel()
    blocked, resume, revoked = threading.Event(), threading.Event(), threading.Event()
    original = d.read
    log = []

    def stall():
        blocked.set()
        resume.wait(1)
        return original()

    def takeover(reason):
        log.append(reason)
        revoked.set()

    with Wheel({"allow_ffb": False}, takeover, backend=d, emergency=lambda: False) as w:
        try:
            d.read = stall
            assert blocked.wait(0.5)
            w.suspend()
            w.resume()
            assert revoked.wait(0.6) and w.snapshot().fault == "Lecture G29 bloquée"
            w.heartbeat(4.0)
            assert w._request is None
        finally:
            resume.set()
    assert log == ["Lecture G29 bloquée"]


def test_takeover_precedes_driver_teardown_and_disarm():
    w, d, log = fixture()
    arm(w, d)
    d.disarm = lambda: log.append("release driver")
    d.sample.brake = 0.8
    w._poll(1.6)
    assert log == ["Frein G29", "release driver"]
    d.close = lambda: log.append("close driver")
    w._disconnect("débranché")
    assert log[-2:] == ["débranché", "close driver"]


def test_f12_works_without_wheel_or_phantom_timeout():
    emergency, revoked = threading.Event(), threading.Event()
    log = []

    def takeover(reason):
        log.append(reason)
        revoked.set()

    with Wheel(
        {"enabled": False}, takeover, backend=VirtualWheel(), emergency=emergency.is_set
    ) as w:
        w.suspend()
        w.resume()
        assert w._watcher is None and not revoked.is_set()
        emergency.set()
        assert revoked.wait(0.5)
    assert log == ["Arrêt d’urgence F12"]


@pytest.mark.parametrize(
    "enabled,allow,expect", [(False, False, False), (True, False, False), (True, True, True)]
)
def test_suspension_timeout_only_when_force_possible(monkeypatch, enabled, allow, expect):
    wheel, device, log = fixture(allow)
    wheel._enabled = enabled
    monkeypatch.setattr(wheel._thread, "is_alive", lambda: True)
    monkeypatch.setattr(wheel._quiet, "wait", lambda seconds: False)
    wheel.suspend()
    assert bool(log) == expect
    assert wheel._suspended.is_set() and not device.armed


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_fast_reversal_cannot_hide_behind_slew_limit(sign):
    w, d, log = fixture()
    arm(w, d)
    for i in range(320, 460):
        tick(w, i * 0.005, sign * min(20.0, (i - 319) * 0.2))
    assert w.snapshot().steering_deg * sign > 8
    count = len(d.pulses)
    tick(w, 2.30, -sign * 10.0)
    assert not d.armed and len(d.pulses) == count and "opposés" in log[-1]


def test_offline_replay_stops_on_gap_without_retrying(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "apex.wheel.DirectInput", lambda: pytest.fail("accès matériel pendant le rejeu")
    )
    seq = [(i * 0.02 + (0.3 if i >= 40 else 0.0), 0.0) for i in range(120)]
    assert replay(seq, prearm=False)["armed_at_s"] is None
    timed = replay(seq)
    assert 0.919 <= timed["takeover_at_s"] <= 0.925 and "Délai" in timed["reason"]
    paused = replay(seq, suspend=True)
    assert paused["pauses"] == 1 and paused["reason"] is None
    assert 0 < paused["active_percent"] < timed["active_percent"] < 100
    assert 0 < replay(seq, brake_at=0.103) <= 4.0
    path = tmp_path / "log.jsonl"
    path.write_text(
        '{"event":"tick","mode":"Autonome","wall":10,"sensor":{"steering_deg":-2}}\n'
        '{"event":"tick","mode":"Autonome","wall":11,"sensor":{"steering_deg":3}}\n'
        '{"event":"tick","mode":"Manuel"}\n'
    )
    assert load_drive(path) == [(0.0, -2.0), (1.0, 3.0)]


def test_startup_pedal_sentinel_blocks_until_initialized():
    w, d, log = fixture()
    d.sample.throttle = d.sample.brake = 1 - 32768 / 65535
    d.sample.buttons = 1 << 11
    w._poll(0.005)
    assert "initialiser" in w.snapshot().interlock and "auto" not in log
    d.sample.throttle = d.sample.brake = 0.0
    w._poll(0.01)
    assert not w.snapshot().interlock and "auto" not in log


@pytest.mark.parametrize("event", ["f12", "cancel"])
def test_held_override_is_visible_to_ui_and_does_not_repeat(event):
    w, d, log = fixture()
    w._emergency = lambda: event == "f12"
    d.sample.buttons = 1 << 10 if event == "cancel" else 0
    for i in range(1, 21):
        w._poll(i * 0.005)
        assert w.snapshot().interlock
    assert log == [w.snapshot().interlock]


def test_motor_follows_without_retriggering_takeover():
    w, d, log = fixture()
    arm(w, d)
    last_target = w.snapshot().target_deg
    assert not w.snapshot().tracking_seen
    for i in range(320, 720):
        tick(w, i * 0.005, min(60.0, (i - 319) * 0.2))
        s = w.snapshot()
        assert s.armed
        assert abs(s.target_deg - last_target) <= 0.200001
        last_target = s.target_deg
    assert 58 < s.steering_deg <= 61
    assert s.tracking_seen
    assert not log
    assert len(d.pulses) > 400
    assert max(abs(x - y) * 450 for x, y in zip(d.pulses, d.pulses[1:])) <= 0.200001


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_slew_limited_target_cannot_hide_diverging_simulation(sign):
    w, d, log = fixture()
    arm(w, d)
    for i in range(320, 365):
        tick(w, i * 0.005, sign * (i - 319) * 0.6)
        if not d.armed:
            break
    assert not d.armed and "Décalage" in log[0]
    assert abs(w.snapshot().steering_deg - w.snapshot().target_deg) < 8
    assert abs(w.snapshot().steering_deg - sign * (i - 319) * 0.6) <= 16.0
    before = len(d.pulses)
    tick(w, (i + 1) * 0.005, 0)
    assert not d.armed and len(d.pulses) == before


def test_large_jump_stops_before_pulse_brief_small_lag_recovers():
    w, d, log = fixture()
    arm(w, d)
    tick(w, 1.6, 9.0)
    tick(w, 1.615, 5.0)
    tick(w, 1.635, 9.0)
    tick(w, 1.640, 5.0)
    assert d.armed and not log
    before = len(d.pulses)
    tick(w, 1.645, 18.0)
    assert not d.armed and "Décalage" in log[0] and len(d.pulses) == before


def test_cut_during_exclusive_acquisition_releases_before_first_pulse():
    w, d, _ = fixture()
    original = d.arm

    def delayed_arm():
        original()
        w.disarm()

    d.arm = delayed_arm
    arm(w, d)
    assert not d.armed and not d.pulses and not w.snapshot().armed


def test_explicit_force_profile_requires_present_wheel():
    d = VirtualWheel()
    d.open = lambda: False
    with Wheel({"allow_ffb": True}, backend=d, emergency=lambda: False) as w:
        assert "absent" in w.snapshot().fault and not w.snapshot().connected
        assert not d.armed and not d.pulses


@pytest.mark.parametrize(
    "event", ["brake", "accelerator", "steering", "button", "freeze", "expiry", "f12"]
)
def test_cutoff_before_next_pulse(event):
    w, d, log = fixture()
    arm(w, d)
    assert d.armed
    if event == "brake":
        d.sample.brake = 0.07
    elif event == "accelerator":
        d.sample.throttle = 0.3
    elif event == "steering":
        d.sample.steering = 0.03
    elif event == "button":
        d.sample.buttons = 1 << 10
    elif event == "f12":
        w._emergency = lambda: True
    elif event == "expiry":
        w._request = 1.44, 0
    before = len(d.pulses)
    w._poll(1.64 if event == "freeze" else 1.6)
    assert len(log) == 1
    assert not d.armed and not w.snapshot().armed
    assert w._request is None and len(d.pulses) == before


def test_brake_has_priority_and_engagement_requires_new_edge():
    w, d, log = fixture(override=False)
    d.sample.buttons = 1 << 11
    d.sample.brake = 0.5
    w._poll(0.01)
    d.sample.brake = 0.0
    w._poll(0.02)
    assert log == ["Frein G29"]
    d.sample.buttons = 0
    d.sample.throttle = 0.4
    w._poll(0.03)
    d.sample.buttons = 1 << 11
    w._poll(0.04)
    w._poll(0.05)
    assert log == ["Frein G29", "auto"]


@pytest.mark.parametrize(
    "cfg",
    [
        {"rotation_deg": 901},
        {"velocity_deg_s": 71},
        {"force_limit": 0.061},
        {"timeout_ms": 201},
        {"arm_button": 10},
        {"cancel_button": -1},
        {"rotation_deg": float("nan")},
        {"engage_button": 25},
        {"cancel_button": True},
    ],
)
def test_bounds(cfg):
    with pytest.raises(ValueError):
        Wheel(cfg)


def test_independent_worker_and_disconnect_latch():
    takeover = threading.Event()
    d = VirtualWheel()
    with Wheel({}, lambda reason: takeover.set(), backend=d, emergency=lambda: False) as w:
        assert w.snapshot().connected
        w.heartbeat(10)
        d.sample.brake = 0.7
        assert takeover.wait(0.5)
        takeover.clear()
        d.lost = True
        assert takeover.wait(0.5)
        assert w.snapshot().fault and not w.snapshot().connected and d.closed


def test_real_supervisor_refuses_reengagement_while_cancel_held():
    from apex.supervision import Mode, Supervisor

    sup = Supervisor({})
    dev = VirtualWheel()
    wheel = Wheel({}, sup.takeover, sup.engage, backend=dev, emergency=lambda: False)
    wheel._connected = True
    released = []
    beam = SimpleNamespace(release=lambda: released.append(True))
    wheel._poll(0.0)
    dev.sample.buttons = 1 << 11
    wheel._poll(0.005)
    sup.service(beam, wheel)
    assert sup.owned
    dev.sample.buttons = 1 << 10
    wheel._poll(0.01)
    sup.service(beam, wheel)
    assert sup.mode == Mode.TAKEOVER and not sup.owned and released == [True]
    sup.engage()  # UI request while the physical button is still down
    sup.service(beam, wheel)
    assert not sup.owned
    dev.sample.buttons = 0
    wheel._poll(0.015)
    sup.service(beam, wheel)
    assert not sup.owned
    dev.sample.buttons = 1 << 11
    wheel._poll(0.02)
    sup.service(beam, wheel)
    assert sup.owned and sup.mode == Mode.STANDBY


def test_timing_virtual():
    from statistics import median, quantiles

    d = VirtualWheel()
    event = threading.Event()
    latencies = []
    with Wheel({}, lambda reason: event.set(), backend=d, emergency=lambda: False) as w:
        for _ in range(50):
            event.clear()
            start = time.perf_counter()
            d.sample.brake = 0.7
            assert event.wait(0.5)
            latencies.append((time.perf_counter() - start) * 1000)
            d.sample.brake = 0.0
            until = time.perf_counter() + 0.5
            while w.snapshot().brake and time.perf_counter() < until:
                time.sleep(0.0005)
    assert not w.snapshot().connected and not w.snapshot().armed
    print(
        "virtual brake -> callback ms (n, median, p95, max)",
        len(latencies),
        median(latencies),
        quantiles(latencies, n=20)[18],
        max(latencies),
    )
