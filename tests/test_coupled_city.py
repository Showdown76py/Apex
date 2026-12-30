"""Coupled cockpit, simulated DirectInput only. No device or BeamNG access."""

import json
import sys
import wave
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from apex.control import Plan
from apex.cues import CockpitCues, _play
from apex.navigation import Navigator, RoadMap
from apex.spring import T
from apex.supervision import Mode, Supervisor
from apex.types import Pose, Prediction
from apex.wheel import DirectInput, Wheel
from scripts.replay_wheel import VirtualWheel

L3 = 1 << 11
L2 = 1 << 7
CONFIG = dict(
    allow_ffb=True,
    position_pulses=True,
    sync_on_arm=True,
    driver_override=True,
    smooth_force=True,
    independent_follow=True,
    velocity_deg_s=240,
    velocity_servo=True,
    high_rate_drive=True,
    coupled_l3=True,
)


def stationary(t=0.0):
    return Pose(t, np.zeros(3), np.eye(3), 0.0)


def forecast(speed=0.0, travel=8.0, terminal=2.8, history=50, lead=0.02, accel=-0.07):
    return Prediction(
        np.column_stack((travel * (T / T[-1]) ** 3, T * 0.0, T * 0.0)),
        action=(0.0, accel),
        details=dict(speed=np.linspace(speed, terminal, 33), history=history, lead_prob=[lead]),
    )


class Stand:
    def __init__(self, initial_buttons=0):
        self.now = 0.0
        self.s = Supervisor(dict(wheel=CONFIG, steering_deg_s=240, engage_from_plan=True))
        self.s.nav.remaining = 100.0
        self.dev = VirtualWheel()
        self.dev.position_step = lambda *args: pytest.fail("unexpected force while aligned")
        self.emergency = False
        self.wheel = Wheel(
            CONFIG,
            self.s.takeover,
            self.s.toggle,
            backend=self.dev,
            clock=lambda: self.now,
            emergency=lambda: self.emergency,
        )
        self.s.stop_force = self.wheel.disarm
        self.wheel._connected = True
        self.controls = []
        self.releases = 0
        self.car_angle = 0.0
        self.step(buttons=initial_buttons)

    def control(self, *values):
        self.controls.append(values)

    def release(self):
        self.releases += 1

    def step(self, buttons=0, angle=0.0, brake=0.0, dt=0.005):
        self.now += dt
        self.dev.sample.buttons = buttons
        self.dev.sample.steering = angle / 450.0
        self.dev.sample.brake = brake
        self.wheel._poll()
        s = self.s
        s.service(self, self.wheel)
        if not s.planning:
            return
        pose = stationary(self.now)
        o = SimpleNamespace(
            epoch=s.epoch,
            pose=pose,
            prediction=forecast(),
            error=None,
            submitted=perf_counter(),
            metrics={},
        )
        assert s.accept(o, pose)
        w = self.wheel.snapshot()
        s.driver_inputs(w)
        cmd = s.tick(pose, dt)
        if s.planning and s.mode == Mode.AUTO:
            assert w.armed and not w.synchronizing
        if s.revoked.is_set():
            assert cmd is None
        if not w.armed or w.synchronizing:
            assert cmd is None or (not cmd.throttle and cmd.brake)
        s.apply(self, self.wheel, cmd, self.car_angle)

    def engage(self):
        for _ in range(10):
            self.step(buttons=L3)
        assert not self.s.planning and not self.dev.armed
        for _ in range(120):
            self.step()
        assert self.s.mode == Mode.AUTO and self.wheel.snapshot().armed
        assert not self.s.wait_follow and self.controls[-1][1] > 0.0


@pytest.mark.parametrize("event", ["wheel", "brake", "L3", "F12", "lost", "heartbeat"])
def test_single_physical_l3_and_latched_takeover(event):
    a = Stand()
    a.engage()
    if event == "wheel":
        a.step(angle=4.0)
    elif event == "brake":
        a.step(brake=0.2)
    elif event == "L3":
        a.step(buttons=L3)
    elif event == "F12":
        a.emergency = True
        a.step()
        a.emergency = False
    elif event == "lost":
        a.wheel.disarm()
        a.step()
    else:
        a.step(dt=0.16)
    for _ in range(110):
        a.step()
    assert a.s.mode == Mode.TAKEOVER and not a.s.owned and not a.dev.armed
    assert a.releases == 1
    a.engage()


def test_no_physical_release_no_power_or_drive():
    a = Stand()
    for _ in range(340):
        a.step(buttons=L2)
    a.step()
    assert not a.s.owned and not a.dev.armed
    # A pending heartbeat alone is insufficient to prepare a motor effect.
    for _ in range(10):
        a.wheel.heartbeat(0.0, waiting=True)
        a.step()
    assert not a.dev.armed
    a.step(buttons=L3)
    a.step(brake=0.2)
    for _ in range(20):
        a.step()
    assert not a.s.owned and not a.dev.armed


def test_held_l3_on_connect_is_not_a_press():
    a = Stand(initial_buttons=L3)
    a.step(buttons=L3)
    for _ in range(120):
        a.step()
    assert not a.s.owned and not a.dev.armed
    a.engage()


@pytest.mark.parametrize("error", [1, -2147467260])  # native cancellation and 0x80004004 from 68
def test_native_arm_refusal_keeps_input_and_requires_another_l3(error):
    a = Stand()
    bridge = Wheel(CONFIG)._device
    assert isinstance(bridge, DirectInput) and bridge.coupled and bridge.constant == 8
    calls = []

    def reject(dev, limit, profile):
        calls.append(profile)
        return error

    bridge._prepare = reject
    bridge.disarm = lambda: calls.append("shared")
    a.dev.arm = bridge.arm
    a.step(buttons=L3)
    for _ in range(150):
        a.step()
    assert calls == ([8] if error == 1 else [8, "shared"])
    assert a.wheel.snapshot().connected and not a.wheel.snapshot().fault
    assert not a.s.owned and a.s.mode == Mode.TAKEOVER
    assert not a.dev.armed and all(not gas for _, gas, _ in a.controls)
    if error < 0:
        assert "0x80004004" in a.s.status
    a.dev.arm = VirtualWheel.arm.__get__(a.dev)
    a.engage()


def test_native_l3_uses_the_coupled_entry_point(monkeypatch):
    # Fake DirectInput entry points. Opening the real wheel is deliberately
    # forbidden here. An old binary fails before opening any hardware.
    from unittest.mock import Mock

    dll = Mock()
    dll.g29_open.return_value = dll.g29_freewheel.return_value = dll.g29_prepare_l3.return_value = 0
    monkeypatch.setattr("apex.wheel.ctypes.CDLL", lambda *_: dll)
    monkeypatch.setattr(Path, "is_file", lambda *_: True)
    bridge = Wheel(CONFIG)._device
    assert bridge.open()
    bridge.arm()
    dll.g29_prepare_l3.assert_called_once_with(bridge.dev, 0.04, 8)
    dll.g29_prepare.assert_not_called()
    del dll.g29_prepare_l3
    with pytest.raises(OSError, match="L3"):
        bridge.open()
    assert dll.g29_open.call_count == 1


def test_l3_released_before_sync_and_press_during_sync_cancels():
    a = Stand()
    a.car_angle = 25.0
    pulses = []

    def follow(target, level):
        pulses.append((a.now, target, level))
        return True

    a.dev.position_step = follow
    a.step(buttons=L3)
    released = a.now
    for _ in range(165):
        a.step()
        if pulses:
            break
    assert pulses and pulses[0][0] - released >= 0.4 and pulses[0][1] > 0
    assert a.wheel.snapshot().synchronizing and a.s.mode == Mode.STANDBY
    assert all(not gas and brake for _, gas, brake in a.controls)
    a.step(buttons=L3)
    for _ in range(125):
        a.step()
    assert not a.s.owned and not a.dev.armed and len(pulses) == 1


def test_l3_after_destination_requires_new_request():
    a = Stand()
    a.engage()
    a.s.nav.remaining = 1.0
    a.step()
    a.step()
    assert not a.dev.armed and a.s.mode == Mode.STOP
    a.s.nav.remaining = 40.0
    a.step()
    assert not a.s.planning
    a.engage()


def test_missing_cues_need_no_audio_backend(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "winsound", None)
    for name in ("ap-engage.wav", "ap-disengage.wav"):
        _play(tmp_path / "sounds" / name)


def test_sounds_follow_engagement_once_even_when_route_changes():
    a = Stand()
    events = []
    sounds = CockpitCues(events.append)

    def sample():
        sounds.update(a.s, a.wheel.snapshot())

    try:
        sample()
        a.step(buttons=L3)
        for _ in range(10):
            a.step()
            sample()
        assert not sounds.active and not events
        a.step(buttons=L3)
        a.step()
        sample()
        assert not sounds.active
        a.engage()
        sample()
        sample()
        a.s.replan()
        sample()
        a.step()
        sample()
        a.step(angle=4.0)
        sample()
        sample()
        assert not sounds.active
        for _ in range(110):
            a.step()
        a.engage()
        sample()
    finally:
        sounds.close()
    assert [p.stem for p in events] == ["ap-engage", "ap-disengage"] * 2
    # Validate any locally installed cues. The WAVs are optional.
    for path in events[:2]:
        if path.is_file():
            with wave.open(str(path)) as clip:
                assert clip.getsampwidth() == 2 and clip.getnframes() > 0


def test_replanning_while_coupled_does_not_repeat_departure():
    a = Stand()
    a.engage()
    a.s.replan()
    a.step()
    assert a.s.mode == Mode.AUTO and a.dev.armed
    assert not a.s.departing and not a.controls[-1][1]


@pytest.mark.parametrize("event", ["new_frame", "timeout", "brake", "loss"])
def test_short_plan_gap_only_coasts_with_live_coupling(event):
    a = Stand()
    a.engage()
    s = a.s
    s.allow_gaps, s.max_age = True, 0.205
    # Keep USB and heartbeats fresh while the next camera sample is late.
    for _ in range(44):
        a.now += 0.005
        a.wheel._poll()
        s.driver_inputs(a.wheel.snapshot())
        cmd = s.tick(stationary(a.now), 0.005)
        s.apply(a, a.wheel, cmd, 0.0)
    assert s.plan is None and not cmd.throttle and cmd.brake and s.gap_count == 1
    assert a.wheel._request[3] and s.planning and a.dev.armed
    if event == "new_frame":
        a.step()
        assert s.mode == Mode.AUTO and s.planning and a.dev.armed
        assert not a.wheel._request[3]
    elif event == "timeout":
        pose = stationary(a.now + 0.105)
        late = SimpleNamespace(
            epoch=s.epoch,
            pose=pose,
            prediction=forecast(),
            error=None,
            submitted=perf_counter(),
            metrics={},
        )
        assert not s.accept(late, pose)
        a.step()
        assert not s.planning and not a.dev.armed
    else:
        if event == "loss":
            a.wheel.disarm()
        a.step(brake=0.3 if event == "brake" else 0.0)
        a.step()
        assert not s.planning and not a.dev.armed


@pytest.mark.parametrize(
    "reason,frozen",
    [
        ("heartbeat", False),
        ("vehicle", False),
        ("plan", False),
        ("telemetry", False),
        ("frozen", True),
    ],
)
def test_reset_in_70_invalidates_requests_and_keeps_cockpit_available(reason, frozen):
    from apex.continuous import resynchronize

    a = Stand()
    a.engage()
    s = a.s
    epoch = s.epoch
    events = []
    s.damage_baseline = 3.0
    a.resync = lambda sample, changed: reason if changed else "telemetry"
    rec = SimpleNamespace(write=lambda kind, **values: events.append((kind, values)))
    generation = 0 if frozen or reason == "telemetry" else 1
    resynchronize(
        a,
        a.wheel,
        s,
        rec,
        SimpleNamespace(t=3.0 if frozen else 3.056, reset_id=generation),
        stationary(3.0),
        0,
        frozen=frozen,
    )
    assert events[0][0] == "interruption" and events[0][1]["reason"] == reason
    assert s.damage_baseline == (None if reason == "vehicle" else 3.0)
    assert not s.owned and s.plan is None and s.mode == Mode.TAKEOVER
    assert not s.accept(SimpleNamespace(epoch=epoch), stationary(3.07))
    for _ in range(120):
        a.step()
    assert not a.dev.armed and not s.planning and a.wheel.snapshot().connected
    a.engage()


@pytest.mark.parametrize(
    "change",
    [
        dict(travel=0.0),
        dict(terminal=0.0),
        dict(lead=0.8),
        dict(history=1),
        dict(speed=11.0),
        dict(accel=-1.0),
    ],
)
def test_engagement_does_not_force_departure(change):
    s = Supervisor(dict(engage_from_plan=True))
    s.mode, s.owned, s.departing, s.last_good = Mode.AUTO, True, True, perf_counter()
    s.nav.remaining = 90.0
    s.plan = Plan(stationary(), forecast(**change))
    cmd = s.tick(stationary(), 0.02)
    assert cmd.brake > 0.0 and not cmd.throttle


def test_channelized_turn_has_one_request_across_intermediate_sample():
    points = [[-20.0, 0.0], [0.0, 0.0], [4.0, -3.5], [10.0, -10.0], [10.0, -50.0], [1.0, -11.0]]
    links = [["b"], ["c", "f"], ["d"], ["e", "f"], ["d"], ["d"]]
    roads = RoadMap(
        {
            chr(97 + i): [[*pt, 0.0], 3.0, edges, [[1, 0]] * len(edges)]
            for i, (pt, edges) in enumerate(zip(points, links))
        }
    )
    n = Navigator(roads)
    groups = n._maneuvers(0, [1, 2, 3, 4])
    assert len(groups) == 1 and groups[0] == pytest.approx([0, 2, -90.0])
    roads.links[2].append(5)
    assert len(n._maneuvers(0, [1, 2, 3, 4])) == 2


def test_67_runout_straddles_old_time_boundary_without_extending_a_push():
    a = Stand()
    w = a.wheel
    w._armed = True
    w._pulse_t, w._last_pulse, w._release_speed = 1.0, -25.0, -185.0
    w._target = -287.7
    w._speed = -61.0
    assert w._coasting(1.155, -290.6, -38.0)
    w._speed = -50.0
    assert w._coasting(1.169, -291.17, -25.0)
    w._speed = -64.0
    assert not w._coasting(1.174, -291.62, -90.0)
    assert not w._coasting(1.179, -291.69, -14.0)


def test_city_ceiling_and_message_limit():
    c = json.loads(Path("configs/city.json").read_text())
    s = Supervisor(c)
    assert s.tracker.speed_limit * 3.6 == pytest.approx(130.0)
    s.instruction("Limite à 130 km/h", stationary())
    assert s.advice.cap * 3.6 == pytest.approx(130.0)
    assert "130" in s.instruction("Limite à 131 km/h", stationary())


@pytest.mark.parametrize("from_plan", [False, True])
def test_cold_standstill_needs_both_camera_times_even_with_positive_action(from_plan):
    s = Supervisor(dict(engage_from_plan=from_plan))
    s.mode, s.owned, s.departing, s.last_good = Mode.AUTO, True, from_plan, perf_counter()
    s.nav.remaining = 90.0
    cold = forecast(speed=4.0, history=4, accel=0.48)
    cold.details["image_pair_complete"] = False
    s.plan = Plan(stationary(), cold)
    cmd = s.tick(stationary(), 0.02)
    assert cmd.brake and not cmd.throttle and s.mode == Mode.AUTO
    assert s.tracker.acceleration == 0.0
    paired = forecast(speed=0.01, history=5, accel=0.48)
    paired.details["image_pair_complete"] = True
    s.plan = Plan(stationary(0.05), paired)
    assert s.tick(stationary(0.05), 0.02).brake < cmd.brake


def test_dashboard_and_governor_measure_to_the_same_arrival_station():
    s = Supervisor(dict(front_arrival=True, tracker={"wheelbase": 3.17}))
    assert s.to_destination is None
    s.nav.remaining = 5.0
    assert s.to_destination == pytest.approx(1.83)
    assert s.nav.remaining == 5.0
    s.nav.remaining = 3.18
    assert s.to_destination == pytest.approx(0.01)
    s.nav.remaining = 3.17
    assert s.to_destination == 0.0
    s.nav.remaining = 2.0
    assert s.to_destination == 0.0


class Rolling(Stand):
    """The local driver keeps BeamNG until both inputs are ready."""

    def __init__(self, speed, car, rim):
        self.speed, self.rim = speed, rim
        self.now, self.controls, self.releases = 1.0, [], 0
        self.dev = VirtualWheel()
        self.dev.sample.steering = rim / 450.0
        self.dev.position_step = lambda *a: pytest.fail("force before handover")
        self.emergency = False
        self.car_angle = car
        self.s = Supervisor(
            dict(
                wheel=dict(CONFIG, speed_map="g29_24"),
                steering_deg_s=240,
                rolling_engage=True,
                realtime=True,
                engage_from_plan=True,
                tracker=dict(steering_smoothing_s=0.05, throttle_smoothing_s=0.1),
            )
        )
        self.s.nav.remaining = 2000.0
        self.s.tracker.speed_limit = 130.0 / 3.6
        self.s.steering_lock = 510.0
        self.wheel = Wheel(
            CONFIG,
            self.s.takeover,
            self.s.toggle,
            backend=self.dev,
            clock=lambda: self.now,
            emergency=lambda: self.emergency,
        )
        self.s.stop_force = self.wheel.disarm
        self.wheel._connected = True
        self.move()

    def move(self, buttons=0, brake=0.0, dt=0.005, image=True, delay=0.06, angle=None, accel=0.45):
        self.now += dt
        self.dev.sample.buttons = buttons
        self.dev.sample.brake = brake
        if angle is not None:
            self.dev.sample.steering = angle / 450.0
        self.wheel._poll()
        s = self.s
        s.service(self, self.wheel)
        if not s.planning:
            return
        pose = Pose(self.now, np.array([self.now * self.speed, 0.0, 0.0]), np.eye(3), self.speed)
        if image and not self.controls:
            exposure = Pose(
                self.now - delay,
                pose.pos - np.array([self.speed * delay, 0.0, 0.0]),
                pose.rotation,
                self.speed,
            )
            pred = Prediction(
                np.column_stack((self.speed * T, T * 0.0, T * 0.0)),
                action=(0.0, accel),
                details=dict(speed=np.full(33, self.speed), history=8, image_pair_complete=True),
            )
            s.accept(
                SimpleNamespace(
                    epoch=s.epoch,
                    pose=exposure,
                    prediction=pred,
                    error=None,
                    submitted=perf_counter(),
                    metrics={},
                ),
                pose,
            )
        w = self.wheel.snapshot()
        s.driver_inputs(w)
        cmd = s.tick(pose, dt, steering_deg=self.car_angle)
        if s.mode == Mode.AUTO:
            assert w.armed and not w.synchronizing
        s.apply(self, self.wheel, cmd, self.car_angle)
        return cmd

    def begin(self):
        for _ in range(10):
            self.move(buttons=L3)
        assert not self.s.owned and not self.controls
        self.move()
        assert self.s.rolling_since is not None


@pytest.mark.parametrize(
    "speed,car,rim",
    [(1.0, -8.0, 0.0), (5.0, 40.0, 35.0), (14.0, -10.0, -13.0), (25.0, 3.0, 3.0), (36.0, 0.0, 0.0)],
)
def test_rolling_l3_waits_without_actuation_then_tracks_from_measured_angle(speed, car, rim):
    a = Rolling(speed, car, rim)
    a.begin()
    when = None
    for _ in range(130):
        c = a.move()
        if a.s.ready_at is not None:
            when = a.s.ready_at
        if c is not None:
            break
        assert not a.controls and a.s.mode == Mode.STANDBY
        assert not a.s.departing and not a.wheel.snapshot().pulse_count
    assert a.s.mode == Mode.AUTO and len(a.controls) == 1
    assert when and a.s.plan.t > when and a.dev.armed
    assert abs(c.steering * 510.0 - car) <= 240.0 * 0.005 + 1.0e-7
    assert c.brake == 0.0 and c.throttle > 0.0
    assert a.s.rolling_since is None


@pytest.mark.parametrize(
    "event", ["wheel", "brake", "L3", "F12", "timeout", "manual", "lost", "stop"]
)
def test_rolling_l3_cancellation_never_writes_controls(event):
    a = Rolling(10.0, -40.0, -35.0)
    a.begin()
    for _ in range(26):
        a.move()
    assert a.wheel.snapshot().armed
    if event == "wheel":
        a.move(angle=a.rim - 4.0)
    elif event == "brake":
        a.move(brake=0.3)
    elif event == "L3":
        a.move(buttons=L3)
    elif event == "F12":
        a.emergency = True
    elif event == "timeout":
        a.s.timeout = 0.15
    elif event == "manual":
        a.s.takeover("Reprise demandée")
    elif event == "lost":
        a.wheel.disarm()
    else:
        a.speed = 0.0
    for _ in range(100):
        a.move(image=False)
    assert a.s.mode == Mode.TAKEOVER and not a.dev.armed
    assert not a.controls and not a.s.owned and a.s.rolling_since is None


def test_rolling_replan_waits_for_new_exposure_and_passes_actual_model_braking():
    a = Rolling(9.0, 23.0, 18.0)
    a.begin()
    for _ in range(100):
        a.move(image=False)
    assert a.s.ready_at and not a.s.wait_follow and not a.controls
    a.s.replan()
    a.car_angle = 18.0
    for _ in range(30):
        c = a.move(accel=-1.0)
        if c is not None:
            break
    assert a.s.mode == Mode.AUTO and c.brake > 0.0 and c.throttle == 0.0
    assert abs(c.steering * 510.0 - 18.0) <= 240.0 * 0.005


@pytest.mark.parametrize("event", ["gear", "damage", "navigation"])
def test_failed_l3_before_first_motion_sample_preserves_manual_inputs(event):
    a = Rolling(14.0, 21.0, 17.0)
    for _ in range(10):
        a.move(buttons=L3)
    a.dev.sample.buttons = 0
    a.now += 0.005
    a.wheel._poll()
    a.s.service(a, a.wheel)
    assert a.s.planning and a.s._check_motion
    if event == "damage":
        a.s.check_damage(0.0)
        a.s.check_damage(31.0)
    else:
        a.s.halt(Mode.HELP if event == "navigation" else Mode.FAULT, event)
    assert a.s.revoked.is_set()
    assert a.s.tick(stationary(a.now), 0.005, steering_deg=a.car_angle) is None
    a.s.apply(a, a.wheel, None, a.car_angle)
    assert not a.controls and not a.dev.armed and a.s.mode == Mode.TAKEOVER


@pytest.mark.parametrize("event", ["arrival", "rejected"])
def test_rolling_l3_has_no_brake_fallback_if_first_command_fails(event):
    from apex.control import Rejected

    a = Rolling(10.0, -38.0, -37.0)
    a.begin()
    if event == "arrival":
        a.s.nav.remaining = 0.0
    else:

        def reject(*args, **kwargs):
            raise Rejected("Trajectoire inexploitable")

        a.s.tracker.update = reject
    for _ in range(110):
        assert a.move() is None
    assert a.s.mode == Mode.TAKEOVER and not a.controls and not a.dev.armed


@pytest.mark.parametrize("pair", [False, None])
def test_rolling_l3_requires_complete_camera_history_and_ready_inputs(pair):
    a = Rolling(12.0, 15.0, 12.0)
    a.begin()
    for _ in range(100):
        a.move(image=False)
    assert a.s.ready_at and not a.controls
    pose = Pose(a.now, np.zeros(3), np.eye(3), 12.0)
    a.s.plan = Plan(pose, forecast(speed=12.0))
    if pair is not None:
        a.s.plan.details["image_pair_complete"] = pair
    assert a.s.tick(pose, 0.005, steering_deg=15.0) is None
    a.s.plan.details["image_pair_complete"] = True
    a.s.follow_ready = False
    assert a.s.tick(pose, 0.005, steering_deg=15.0) is None
    assert not a.controls and a.s.wait_follow and a.s.rolling_since


@pytest.mark.parametrize("event", ["normal", "no_frame", "brake"])
def test_acquisition_time_is_not_taken_out_of_the_passive_interval(event):
    a = Rolling(12.0, 5.8, 5.1)
    a.s.timeout = 0.5
    a.begin()
    # The 77 handover overran its shared clock by 13 ms. Reproduce
    # a larger acquisition delay, keeping the active timeout unchanged.
    a.s.rolling_since -= 0.11
    request_time = a.s.rolling_since
    for i in range(125):
        cmd = a.move(image=event != "no_frame", brake=0.2 if event == "brake" and i == 80 else 0.0)
        if cmd is not None:
            break
        assert not a.controls and not a.wheel.snapshot().pulse_count
    if event == "normal":
        assert a.now - request_time > 0.50 and a.s.mode == Mode.AUTO and len(a.controls) == 1
    else:
        assert not a.controls and a.s.mode == Mode.TAKEOVER and not a.dev.armed


@pytest.mark.parametrize("event", ["brake", "button", "new_destination", "unfinished"])
def test_departure_after_arrival_does_not_repeat_the_old_loop(event):
    a = Stand()
    graph = RoadMap(
        {
            "a": [[0, 0, 0], 4, ["b"]],
            "b": [[40, 0, 0], 4, ["c"]],
            "c": [[40, 40, 0], 4, ["d"]],
            "d": [[0, 40, 0], 4, ["a"]],
        }
    )
    nav = a.s.nav = Navigator(graph)
    nav.go(stationary(), 1)
    a.engage()
    if event != "unfinished":
        nav.remaining = 2.7
        a.step()
        a.step()
        assert a.s.mode == Mode.STOP and a.s.arrived and not a.dev.armed
        assert nav.destination == 1
    if event == "new_destination":
        nav.go(stationary(), 2)
        a.s.arrived = False
        a.engage()
        assert nav.destination == 2 and nav.route == [1, 2]
        return
    a.s.advice.advice = [("slow", 5.0), ("route", (1, set()))]
    a.step(buttons=L3 if event == "button" else 0, brake=0.13 if event != "button" else 0.0)
    a.step()
    assert a.s.mode == Mode.TAKEOVER and not a.s.owned and not a.dev.armed
    if event == "unfinished":
        assert nav.destination == 1 and nav.route == [1]
        return
    assert a.s.advice.advice == [("slow", 5.0)] and not a.s.arrived
    nav.update(
        Pose(
            1.0,
            np.array([40.0, 25.0, 0.0]),
            np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            10.0,
        )
    )
    assert nav.destination is None and not nav.route and not nav.reroutes
    assert nav.remaining is None and not nav.last_pulse and not nav.maneuvers
    assert not nav.sections() and not nav.conflict
    a.step(buttons=L3)
    for _ in range(120):
        a.step()
    # With no route there is no plan-assisted launch. A new L3 can
    # engage free driving, while a stationary hold is still respected.
    assert a.s.mode == Mode.AUTO and not nav.route and a.dev.armed
    assert a.controls[-1][1] == 0.0 and a.controls[-1][2] > 0.0
