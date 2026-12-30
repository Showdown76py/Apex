"""DirectInput reports from simulated encoder motion. No physical effects."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from apex.wheel import Wheel
from scripts.replay_wheel import VirtualWheel

L3 = 1 << 11
PROFILE = dict(
    allow_ffb=True,
    position_pulses=True,
    sync_on_arm=True,
    driver_override=True,
    smooth_force=True,
    independent_follow=True,
    coupled_l3=True,
    high_rate_drive=True,
    velocity_servo=True,
    velocity_deg_s=240,
)


class Rig:
    def __init__(self, sign):
        self.sign, self.now = sign, 1.0
        self.events, self.writes = [], []
        self.dev = VirtualWheel()
        self.dev.position_step = lambda *a: self.writes.append(a) is None
        self.f12 = False
        self.w = w = Wheel(
            PROFILE,
            self.events.append,
            backend=self.dev,
            emergency=lambda: self.f12,
            clock=lambda: self.now,
        )
        w._armed = w._connected = self.dev.armed = True
        w._prev_time, w._prev_buttons = self.now, 0
        self.goal = 0.0

    def sample(self, angle, *, dt=0.005, buttons=0, brake=0.0, fresh=True):
        self.now += dt
        self.dev.sample.steering = self.sign * angle / 450.0
        self.dev.sample.buttons = buttons
        self.dev.sample.brake = brake
        if fresh:
            self.w.heartbeat(self.sign * self.goal)
        self.w._poll()
        return self.w.snapshot()


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "gesture", ["nudge", "turn", "reverse", "brake", "button", "f12", "timeout", "peak"]
)
def test_transient_contact_and_deliberate_steering(sign, gesture):
    r = Rig(sign)
    # A single 0.8° encoder report is 160°/s, but not a sustained turn.
    assert r.sample(0.8).armed
    assert not r.writes and not r.events
    if gesture == "nudge":
        for _ in range(35):
            assert r.sample(0.8).armed
        assert r.w._touch is None and not r.writes
        assert r.w.pop_cut_trace() is None
        return
    if gesture == "turn":
        for a in (1.0, 1.5, 2.0, 2.5, 3.0):
            assert r.sample(a).armed
        s = r.sample(3.2)
        assert r.events == ["Reprise au volant"]
    elif gesture == "reverse":
        s = r.sample(-3.3)
    elif gesture == "brake":
        s = r.sample(0.8, brake=0.12)
        assert r.events == ["Frein G29"]
    elif gesture == "button":
        s = r.sample(0.8, buttons=L3)
        assert r.events == ["Désengagement L3"]
    elif gesture == "f12":
        r.f12 = True
        s = r.sample(0.8)
        assert r.events == ["Arrêt d’urgence F12"]
    elif gesture == "peak":
        s = r.sample(1.7)
        assert "interrompu" in r.events[0]
    else:
        s = r.sample(0.8, dt=0.18, fresh=False)
        assert "Délai" in r.events[0]
    assert not s.armed and not r.dev.armed and not r.writes
    trace = r.w.pop_cut_trace()
    assert trace["reason"] == r.events[0] and len(trace["samples"]) >= 2
    assert r.w.pop_cut_trace() is None
    samples = [
        SimpleNamespace(**dict(zip(trace["fields"], v, strict=True))) for v in trace["samples"]
    ]
    assert samples[0].gesture_hold and samples[0].writes == 0
    assert samples[-1].rim == pytest.approx(s.steering_deg)
    json.dumps(trace, allow_nan=False)


@pytest.mark.parametrize("sign", [-1, 1])
def test_slow_turn_from_a_preexisting_error(sign):
    r = Rig(sign)
    r.w._angle = sign * 2.9
    for _ in range(180):
        assert r.sample(2.9).armed
    for i in range(1, 11):
        assert r.sample(2.9 + 0.1 * i).armed
    for i in range(11, 14):
        s = r.sample(2.9 + 0.1 * i)
        if not s.armed:
            break
    assert not s.armed and not r.writes and r.events == ["Reprise au volant"]
    trace = r.w.pop_cut_trace()
    assert len(trace["samples"]) == 96


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("event", ["brake", "button", "f12", "opposition", "none"])
def test_first_sample_against_live_effort_and_cut_inputs(sign, event):
    r = Rig(sign)
    r.w._pulse_t, r.w._last_pulse = r.now, 22.0 * sign
    r.w._angle = 0.0
    r.w._target = r.goal = 0.0
    r.f12 = event == "f12"
    s = r.sample(
        -0.81 if event == "opposition" else 0.0,
        brake=0.08 if event == "brake" else 0.0,
        buttons=L3 if event == "button" else 0,
    )
    assert s.armed == (event == "none")
    assert not r.writes
    if event == "opposition":
        assert r.events == ["Reprise au volant"]


# Representative terminal reports from 77. Prior motion is reconstructed
# from dashboard data, not a purported USB recording of the lost samples.
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "ref,goal,raw,filtered,demand,driven,release,age",
    [
        (1.3, 2.0, 156.0, 131.0, 77.0, 117.0, 122.0, 0.069),
        (4.4, 18.0, 237.0, 192.0, 137.0, 160.0, 165.0, 0.034),
        (1.8, 2.0, 226.0, 182.0, 127.0, 179.0, 190.0, 0.068),
        # 82, unpowered and decelerating inside the reference at the exit.
        (0.23, 6.46, 197.18, 164.42, 109.72, 169.17, 164.13, 0.0816),
    ],
)
@pytest.mark.parametrize(
    "event", ["passive", "brake", "F12", "aged", "repeated", "excess", "unpowered", "opposite"]
)
def test_demand_drop_does_not_accuse_a_free_rim(
    sign, ref, goal, raw, filtered, demand, driven, release, age, event
):
    r = Rig(sign)
    w = r.w
    dt = 0.005
    w._pulse_t = 1.0 + dt - (0.120 if event == "aged" else age)
    w._last_pulse = (-25.0 if event == "opposite" else 25.0) * sign
    w._release_demand = (0.0 if event == "unpowered" else driven) * sign
    w._release_speed = release * sign
    w._demand = demand * sign
    r.goal = goal
    w._target = ref * sign
    if event == "repeated":
        raw, w._speed_hold = 430.0, 1
    if event == "excess":
        filtered = 275.0
    w._speed = ((filtered - 0.2 * raw) / 0.8) * sign
    w._angle = -raw * dt * sign
    r.f12 = event == "F12"
    s = r.sample(0.0, brake=0.15 if event == "brake" else 0.0)
    assert s.armed == (event == "passive") and not r.writes
    if event == "passive":
        assert s.velocity_deg_s == pytest.approx(filtered * sign)
        assert s.pulse_percent == 0.0
        assert r.w.pop_cut_trace() is None
        assert not r.sample(0.3, buttons=L3).armed
        trace = r.w.pop_cut_trace()
        assert trace["samples"][0][trace["fields"].index("passive")]
    else:
        assert len(r.events) == 1 and not r.dev.armed


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle,reference,delta", [(3.59, 0.0, 0.48), (0.91, -3.11, 0.36)])
def test_contact_on_top_of_77_residual_offset(sign, angle, reference, delta):
    # 734.25..734.42 and 64.41..64.52. Reconstruct the ~50 Hz
    # snapshots at 5 ms spacing. A nudge should withhold power only.
    r = Rig(sign)
    r.goal = reference
    r.w._angle, r.w._target = angle * sign, reference * sign
    for _ in range(20):
        assert r.sample(angle).armed
    for i in range(1, 11):
        assert r.sample(angle + delta * i / 10).armed
    assert r.w._touch and not r.writes
    for _ in range(20):
        assert r.sample(angle + delta).armed
    assert r.w._touch is None and not r.events and not r.writes
    # Genuine steering can still transfer control after the initial touch.
    for i in range(1, 12):
        s = r.sample(angle + delta + i * 0.12)
        if not s.armed:
            break
    assert not r.dev.armed and r.events == ["Reprise au volant"]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("kind", ["nudge", "brake", "steer", "button", "f12"])
def test_passive_speed_peak_then_free_runout(sign, kind):
    r = Rig(sign)
    w = r.w
    w._pulse_t, w._last_pulse = 0.936, 26.0 * sign
    w._release_demand = 117.0 * sign
    w._release_speed = 122.0 * sign
    w._demand = 77.0 * sign
    r.goal, w._target = 1.8, 1.3 * sign
    w._speed = 124.75 * sign
    w._angle = -0.78 * sign
    assert r.sample(0.0).armed
    angle = 0.0
    for i in range(1, 46):
        vel = max(0.0, 126.0 - 8.0 * i)
        angle += 0.005 * vel
        trigger = i == 7
        r.f12 = trigger and kind == "f12"
        s = r.sample(
            angle - (4.8 if trigger and kind == "steer" else 0.0),
            buttons=L3 if trigger and kind == "button" else 0,
            brake=0.15 if trigger and kind == "brake" else 0.0,
        )
        if trigger and kind != "nudge":
            assert not s.armed and not r.dev.armed and not r.writes
            assert len(r.events) == 1
            return
        assert s.armed and not r.writes and not r.events


# The encoder windows have no simulation, absolute clock or device ID.
# Capture the same last reports that stopped the 78, in both directions.
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("case", [0, 1, 2])
@pytest.mark.parametrize("event", ["before", "free", "brake", "steer", "reverse", "L3", "f12"])
def test_observed_runout_and_countersteer(sign, case, event):
    fixture = Path(__file__).with_name("fixtures") / "g29_runout.json"
    data = json.loads(fixture.read_bytes())[case]
    reports = [
        SimpleNamespace(**dict(zip(data["fields"], v, strict=True))) for v in data["samples"]
    ]
    r = Rig(sign)
    w = r.w
    if event == "before":
        # Reconstruct both historical conditions. The old passive window
        # also counted the 10 ms pulse as already unpowered.
        old_passive = w._passive_follow
        w._passive_follow = lambda now, *a: now - w._pulse_t <= 0.080 and old_passive(now, *a)
        w._runout_trend = lambda *a: False
    w._pulse_t = 1.0
    w._last_pulse = sign * data["level"]
    w._release_speed = sign * data["release"]
    w._release_demand = sign * data["driven"]
    for q in reports[:-1]:
        w._target, w._speed = sign * q.target, sign * q.filtered
        w._coasting(1.0 + q.age, sign * q.rim, sign * q.raw)
    q = reports[-1]
    r.now = w._prev_time = 1.0 + q.age - q.dt
    r.goal = q.game
    w._target, w._demand, w._profile_rate = sign * q.target, sign * q.demand, sign * q.ramp
    w._angle, w._speed = sign * reports[-2].rim, sign * reports[-2].filtered
    r.f12 = event == "f12"
    gap = 1.0 if data["level"] > 0.0 else -1.0
    turn = 1.55 if event == "steer" else -7.0 if event == "reverse" else 0.0
    s = r.sample(
        q.rim + turn * gap,
        dt=q.dt,
        brake=0.13 if event == "brake" else 0.0,
        buttons=L3 if event == "L3" else 0,
    )
    assert not r.writes
    if not turn:
        assert s.raw_velocity_deg_s == pytest.approx(sign * q.raw, abs=0.003)
        assert s.velocity_deg_s == pytest.approx(sign * q.filtered, abs=0.003)
    if event == "free":
        assert s.armed and not r.events and w._coast_sample
    else:
        assert not s.armed and not r.dev.armed and r.events
        if event == "before":
            assert ("Effort opposé" if case == 0 else "suivi interrompu") in r.events[0]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "event", ["settle", "nudge", "steer", "brake", "L3", "f12", "catch", "jam"]
)
def test_idle_offset_does_not_reload_gears(sign, event):
    # Drive 78, 1079 s. The last 0.3° correction ended up fighting
    # stiction for 160 ms while the car was nearly straight.
    r = Rig(sign)
    r.w._angle = 6.89 * sign
    r.w._target = 2.90 * sign
    for i in range(120):
        r.goal = max(1.12, 2.9 - i * 0.022)
        assert r.sample(6.89).armed
        assert not r.writes
    if event == "settle":
        for i in range(160):
            r.goal += 0.01
            assert r.sample(6.89).armed
        assert not r.events and not r.writes
    elif event == "nudge":
        for i in range(32):
            assert r.sample(6.89 + min(0.42, 0.07 * i)).armed
        assert not r.events and not r.writes
    elif event in ("catch", "jam"):
        # A true turn builds the normal bounded request. A physical jam
        # must still trip the independent stall protection.
        for i in range(120):
            r.goal -= 0.7
            s = r.sample(6.89)
            if r.writes and event == "catch":
                assert i < 6 and s.armed
                assert all(abs(v) <= 2400 for _, v in r.writes)
                return
            if not s.armed:
                break
        assert event == "jam" and not s.armed and "immobile" in r.events[0]
    else:
        for i in range(1, 21):
            r.f12 = event == "f12"
            s = r.sample(
                6.89 + (0.09 * i if event == "steer" else 0.0),
                buttons=L3 if event == "L3" else 0,
                brake=0.3 if event == "brake" else 0.0,
            )
            if not s.armed:
                break
        assert not s.armed and not r.dev.armed and not r.writes
        if event == "steer":
            assert r.events == ["Reprise au volant"]
        else:
            assert i == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_free_travel_starts_at_effect_expiry_and_never_renews(sign):
    r = Rig(sign)
    w = r.w
    w._pulse_t, w._last_pulse = 1.0, 0.28 * sign
    w._speed, w._release_speed = 164.42 * sign, 164.13 * sign
    w._release_demand = 169.17 * sign
    w._target = 0.23 * sign
    for age, expected in [(0.009, False), (0.0816, True), (0.0899, True), (0.0901, False)]:
        assert w._passive_follow(1.0 + age, 0.0, 197.18 * sign, 6.46 * sign) == expected
        assert not w._passive_follow(1.0 + age, 0.0, -197.18 * sign, 6.46 * sign)
    assert not r.writes
