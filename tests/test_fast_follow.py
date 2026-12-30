"""Stress the actual follow loop against a virtual motor. No hardware I/O."""

import math

import pytest

from apex.supervision import Mode, Supervisor
from apex.wheel import FOLLOW_TRAVEL, Wheel, WheelState, converging, ramp_damping
from scripts.replay_wheel import VirtualWheel

CONFIG = dict(
    allow_ffb=True,
    position_pulses=True,
    sync_on_arm=True,
    driver_override=True,
    smooth_force=True,
    independent_follow=True,
    velocity_deg_s=64,
    speed_map="g29_24",
)


@pytest.mark.parametrize("side", [-1, 1])
def test_ramp_damping_only_reduces_moving_effort(side):
    # Fast motor, simulated free unwinding during the second full trip.
    # A lagging filtered speed still looks slower than the requested ramp.
    def adjusted(raw, filtered, rate):
        return side * ramp_damping(2700 * side, side * raw, side * filtered, side * rate)

    assert adjusted(150.0, 135.0, 170.0) == 2625
    assert adjusted(211.0, 179.0, 177.0) < adjusted(211.0, 179.0, 220.0)
    assert adjusted(150.0, 155.0, 170.0) == 2700
    assert adjusted(150.0, 155.0, -170.0) == 2700
    assert adjusted(700.0, 120.0, 20.0) == 0
    assert ramp_damping(0, 200.0, 180.0, 50.0) == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_suppress_residual_effort_when_simulated_angle_turns_back(side):
    # 70, 175.567 and 180.936 s. The virtual wheel had already reversed.
    assert converging(side * 101.4, side * 115.08, side * (101.4 - 97.9) / 0.015, -side * 84.0)
    assert converging(side * 101.8, side * 89.77, side * (101.8 - 105.7) / 0.017, side * 117.0)
    assert not converging(side * 101.8, side * 55.0, -side * 220.0, side * 117.0)
    assert not converging(side * 101.8, side * 89.77, side * 220.0, side * 117.0)
    assert not converging(side * 101.8, side * 89.77, -side * 220.0, -side * 117.0)
    assert not converging(side * 101.8, side * 89.77, -side * 220.0, 0.0)


@pytest.mark.parametrize("lock", [450.0, 510.0, 540.0])
@pytest.mark.parametrize("car_rate", [160.0, 240.0])
def test_car_steering_unaffected_by_tracking_error(lock, car_rate):
    s = Supervisor(dict(wheel=CONFIG, steering_deg_s=car_rate))
    s.steering_lock = lock
    s.owned, s.mode = True, Mode.AUTO
    for armed in (False, True):
        s.driver_inputs(WheelState(connected=True, armed=armed, steering_deg=70.0, target_deg=75.0))
        last = s.tracker.steering
        cmd = s.tracker.spring_control(3.0, (-3.0, 0.1), 0.05, 10.0, None)
        assert (cmd.steering - last) * lock / 0.05 == pytest.approx(car_rate)


def exercise(
    event="normal", friction=1650, sample_period=4, high_rate=False, gain=0.13, car_rate=160.0
):
    dev = VirtualWheel()
    now = speed = goal = 0.0
    log, writes, rows = [], [], []

    def send(target, level):
        angle = dev.sample.steering * 450
        assert dev.armed and not dev.sample.buttons and now >= 2.4
        assert level * (goal - angle) > 0 and level * (target - angle) > 0
        assert abs(level) <= (3000 if high_rate else 2050) and abs(target - angle) <= 8
        if abs(level) > 2400:
            assert speed * level > 0 and abs(speed) > 30
        writes.append((now, level))
        return True

    dev.position_step = send
    cfg = (
        dict(CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True)
        if high_rate
        else CONFIG
    )
    full = event == "full_lock"
    if full:
        cfg["coupled_l3"] = True
    w = Wheel(
        cfg,
        log.append,
        backend=dev,
        clock=lambda: now,
        emergency=lambda: event == "F12" and now >= 3.55,
    )
    w._connected = True
    w._poll()
    for i in range(1, 4301):
        now = 0.005 * i
        dev.sample.buttons = (1 << 11 if full else 128) if 20 <= i < 400 else 0
        if i == 710:
            if event == "brake":
                dev.sample.brake = 0.3
            if event == "L3":
                dev.sample.buttons = 1 << 11
            if event == "manual":
                dev.sample.steering -= 5.0 / 450
            if event in ("overspeed", "spike"):
                dev.sample.steering += 0.65 / 450
        if event == "overspeed" and i == 711:
            dev.sample.steering += 0.9 / 450
        level = writes[-1][1] if writes and now - writes[-1][0] < 0.010 else 0.0
        desired = math.copysign(max(0, abs(level) - friction) * gain, level)
        speed += 0.16 * (desired - speed)
        if event != "jam" or i < 710:
            dev.sample.steering += speed * 0.005 / 450
        if i % sample_period == 0 and (event != "expired" or i < 710):
            if full:
                if now < 8.0:
                    goal = min(540.0, max(0.0, (now - 3.0) * car_rate))
                elif now < 16.5:
                    goal = max(-540.0, 540.0 - (now - 8.0) * car_rate)
                else:
                    goal = min(0.0, -540.0 + (now - 16.5) * car_rate)
            elif event == "jitter":
                goal = 2.5 * math.sin(5 * now) if now > 3.0 else 0.0
            elif event == "jump" and i >= 710:
                goal = -300.0
            elif event == "reverse" and now > 3.55:
                goal = max(-80.0, 0.55 * car_rate - (now - 3.55) * car_rate)
            elif now < 8.0:
                goal = min(180.0, max(0.0, (now - 3.0) * car_rate))
            elif now < 16.5:
                goal = max(-180.0, 180.0 - (now - 8.0) * car_rate)
            else:
                goal = min(0.0, -180.0 + (now - 16.5) * car_rate)
            w.heartbeat(goal, waiting=full and now < 2.5)
        w._poll()
        state = w.snapshot()
        if full and state.armed:
            assert state.travel_limited == (abs(goal) > FOLLOW_TRAVEL)
        if event == "spike" and i in (710, 711):
            assert state.armed and writes[-1][0] < 3.55
        rows.append(
            (
                now,
                goal,
                state.steering_deg,
                state.target_deg,
                state.velocity_deg_s,
                state.catching_up,
            )
        )
        if log or state.manual_steer:
            break
    return state, log, rows


@pytest.mark.parametrize("gain", [0.13, 0.16, 0.205])
def test_full_car_lock_preserves_coupling_and_follows_on_return(gain):
    s, log, rows = exercise("full_lock", friction=1540, high_rate=True, gain=gain, car_rate=240.0)
    assert not log and s.armed and not s.travel_limited, (log, rows[-1])
    assert max(abs(r[3]) for r in rows) <= FOLLOW_TRAVEL
    assert max(abs(r[2]) for r in rows) < 425.0
    for t, sign in ((8.0, 1), (16.5, -1), (21.5, 0)):
        _, car, rim, goal, _, catching_up = rows[round(t * 200) - 1]
        assert car == sign * 540.0
        assert abs(rim - sign * FOLLOW_TRAVEL) <= 4.5 and not catching_up


@pytest.mark.parametrize("side", [-1, 1])
def test_69_no_false_takeover_during_unpowered_runout(side):
    # 69, 60.03–60.09 s. Measured USB samples up to the last tick before
    # takeover, then a deceleration crossing the old 4.5 degree boundary.
    cfg = dict(
        CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True, coupled_l3=True
    )
    dev = VirtualWheel()
    dev.position_step = lambda *_: pytest.fail("force during unpowered deceleration")
    log = []
    now = 0.0
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: now, emergency=lambda: False)
    w._connected = w._armed = dev.armed = True
    w._pulse_t, w._last_pulse, w._release_speed = 0.0, 26.53 * side, 172.6 * side
    w._target = 327.136 * side
    w._speed = 116.725 * side
    assert w._coasting(0.113, 327.528 * side, 67.045 * side)
    w._speed = 116.088 * side
    assert w._coasting(0.122, 328.503 * side, 143.116 * side)
    w._speed = 90.536 * side
    assert w._coasting(0.144, 330.124 * side, 77.75 * side)
    w._speed = 83.967 * side
    assert w._coasting(0.153, 330.755 * side, 61.89 * side)
    w._prev_time, w._prev_buttons, w._angle = 0.153, 0, 330.755 * side
    for n, angle in enumerate(
        [331.06, 331.34, 331.59, 331.81, 332.0, 332.16, 332.29, 332.39, 332.46, 332.5]
    ):
        now = 0.158 + 0.005 * n
        dev.sample.steering = angle * side / 450.0
        w.heartbeat(310.0 * side)
        w._poll()
        assert w.snapshot().armed and not log
    # A new push in the same direction is still a takeover.
    now += 0.005
    dev.sample.steering = 333.15 * side / 450.0
    w.heartbeat(310.0 * side)
    w._poll()
    assert not w.snapshot().armed and log == ["Reprise au volant"]


@pytest.mark.parametrize("friction", [1480, 1650])
@pytest.mark.parametrize("period", [2, 4, 10])
def test_160_and_recovery(friction, period):
    state, log, rows = exercise(friction=friction, sample_period=period)
    assert not log and state.armed, (log, rows[-1])
    assert max(abs(g - a) for t, g, a, q, v, c in rows if c) > 80.0
    assert max(abs(q - a) for t, g, a, q, v, c in rows) < 8.0
    for t in (8.0, 16.5, 21.5):
        _, g, a, q, v, c = rows[round(t * 200) - 1]
        assert abs(g - a) <= 3.1 and not c


def test_reversal_discards_outdated_motion():
    state, log, rows = exercise("reverse")
    assert not log and state.armed, (log, rows[-1])
    assert abs(state.steering_deg + 80.0) <= 3.1


@pytest.mark.parametrize(
    "event", ["brake", "F12", "L3", "expired", "jam", "jump", "manual", "overspeed"]
)
def test_cut_while_catching_up(event):
    state, log, rows = exercise(event)
    assert any(r[-1] for r in rows)
    assert not state.armed and rows[-1][0] < 4.0
    assert state.manual_steer == (event == "manual")
    assert bool(log) != state.manual_steer
    if event == "overspeed":
        assert abs(state.trip_raw_deg_s) > 145
    if event == "jam":
        assert "immobile" in log[0]


def test_timeout_when_motor_cannot_catch_up():
    state, log, rows = exercise(friction=1920)
    assert not state.armed and "rattrapage" in log[0], (log, rows[-1])


def test_small_corrections_never_load_stationary_gears():
    state, log, rows = exercise("jitter")
    assert state.armed and not log and state.pulse_count == 0


def test_one_fast_usb_report_inhibits_effort_without_disengaging():
    state, log, rows = exercise("spike")
    assert state.armed and not log and state.skipped_speed_samples == 1
    assert state.peak_raw_deg_s > 145 and state.trip_raw_deg_s is None
    assert abs(state.steering_deg) < 3.1


@pytest.mark.parametrize("event", ["normal", "reverse", "brake", "F12", "jam", "manual", "jump"])
@pytest.mark.parametrize("gain", [0.13, 0.16, 0.205])
@pytest.mark.parametrize("car_rate", [160.0, 240.0])
def test_fast_physical_follow(event, gain, car_rate):
    state, log, rows = exercise(event, friction=1540, high_rate=True, gain=gain, car_rate=car_rate)
    if event in ("normal", "reverse"):
        assert not log and state.armed, (log, rows[-1])
        assert abs(state.steering_deg - rows[-1][1]) <= 4.5
        assert max(abs(r[4]) for r in rows) > 100.0
    else:
        assert not state.armed and rows[-1][0] < 4.0
        assert state.manual_steer == (event == "manual")


@pytest.mark.parametrize("side", [-1, 1])
def test_opposing_encoder_motion_can_precede_speed_filter_reversal(side):
    dev = VirtualWheel()
    dev.position_step = lambda *args: pytest.fail("no renewal during countersteer")
    cfg = dict(CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True)
    log = []
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: 1.0, emergency=lambda: False)
    w._connected = w._armed = dev.armed = True
    w._prev_time, w._prev_buttons = 0.995, 0
    w._target, w._angle, w._speed = 54.0 * side, 50.0 * side, 215.0 * side
    w._pulse_t, w._last_pulse, w._demand = 0.995, 26.0 * side, 200.0 * side
    dev.sample.steering = 46.1 * side / 450.0
    w.heartbeat(92.0 * side)
    w._poll()
    assert w.snapshot().manual_steer and not w.snapshot().armed and not dev.armed
    assert not log


@pytest.mark.parametrize("event", ["coast", "push", "brake", "later", "L3"])
@pytest.mark.parametrize("side", [-1, 1])
def test_real_runout_at_steering_reversal_is_not_driver_input(event, side):
    # Run 58: 142.95° reference, 146.2° measured, 42°/s and falling.
    dev = VirtualWheel()
    dev.position_step = lambda *args: pytest.fail("motor must stay quiet")
    cfg = dict(CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True)
    log = []
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: 1.0, emergency=lambda: False)
    w._connected = w._armed = dev.armed = True
    w._pulse_t = 0.70 if event == "later" else 0.89
    w._last_pulse = 22.6 * side
    w._prev_time = 0.995
    w._prev_buttons = 0
    w._target, w._angle, w._speed = 142.95 * side, 146.09 * side, 47.0 * side
    dev.sample.steering = (146.55 if event == "push" else 146.2) * side / 450
    if event == "brake":
        dev.sample.brake = 0.3
    if event == "L3":
        dev.sample.buttons = 1 << 11
    w.heartbeat(143.15 * side)
    w._poll()
    s = w.snapshot()
    assert s.armed == (event == "coast")
    assert s.manual_steer == (event in ("push", "later"))
    assert bool(log) == (event in ("brake", "L3"))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["slow", "late", "faster", "absolute", "brake"])
def test_deceleration_before_target_powers_nothing(case, side):
    # Run 60: the target slowed before the filtered velocity caught up.
    dev = VirtualWheel()
    dev.position_step = lambda *args: pytest.fail("unpowered runout")
    cfg = dict(CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True)
    log = []
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: 1.0, emergency=lambda: False)
    w._connected = w._armed = dev.armed = True
    w._pulse_t = 0.7 if case == "late" else 0.89
    w._last_pulse = 26.26 * side
    w._prev_time = 0.995
    w._prev_buttons = 0
    w._target = -333.66 * side
    w._angle = -334.45 * side
    w._speed = (330.0 if case == "absolute" else 114.0) * side
    w._demand = 55.0 * side
    dev.sample.steering = (-333.79 if case == "faster" else -333.91) * side / 450
    if case == "brake":
        dev.sample.brake = 0.3
    w.heartbeat(-331.0 * side)
    w._poll()
    assert w.snapshot().armed == (case == "slow")
    assert bool(log) == (case != "slow")


@pytest.mark.parametrize("side", [-1, 1])
def test_usb_sample_can_rise_during_deceleration_without_new_power(side):
    # Run 61. 123°/s instantaneously, 106°/s filtered, 130°/s at release.
    dev = VirtualWheel()
    dev.position_step = lambda *args: pytest.fail("unpowered runout")
    cfg = dict(CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True)
    log = []
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: 1.0, emergency=lambda: False)
    w._connected = w._armed = dev.armed = True
    w._pulse_t, w._last_pulse, w._release_speed = 0.915, -24.74 * side, -130.0 * side
    w._prev_time = 0.995
    w._prev_buttons = 0
    w._target, w._angle, w._speed = -240.94 * side, -238.25 * side, -102.0 * side
    w._demand = -55.0 * side
    dev.sample.steering = -238.865 * side / 450
    w.heartbeat(-239.58 * side)
    w._poll()
    assert w.snapshot().armed and not log
    assert w.snapshot().pulse_percent == 0.0


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("event", ["normal", "reversal", "stale", "brake", "counter", "L3", "F12"])
def test_command_can_only_veto_torque(side, event):
    # The outgoing steering command can reverse a few camera frames
    # before the measured angle. It is not a new reference.
    log, writes = [], []
    now = 0.9 if event == "stale" else 0.985
    dev = VirtualWheel()

    def send(target, level):
        writes.append((target, level))
        return True

    dev.position_step = send
    cfg = dict(
        CONFIG, velocity_deg_s=240, velocity_servo=True, high_rate_drive=True, coupled_l3=True
    )
    w = Wheel(cfg, log.append, backend=dev, clock=lambda: now, emergency=lambda: event == "F12")
    w._connected = w._armed = dev.armed = True
    w.heartbeat(78.0 * side, command_deg=77.0 * side)
    now = 1.0
    w._prev_time, w._prev_buttons = 0.995, 0
    w._target, w._angle, w._speed = 64.0 * side, 58.0 * side, 150.0 * side
    w._pulse_t, w._last_pulse, w._demand = 0.995, 26.0 * side, 150.0 * side
    w._last_car = 0.985, 78.0 * side
    w._car_trend = 150.0 * side
    w._profile_rate = 160.0 * side
    dev.sample.steering = (54.0 if event == "counter" else 58.75) * side / 450.0
    dev.sample.brake = 0.3 if event == "brake" else 0.0
    dev.sample.buttons = (1 << 11) if event == "L3" else 0
    w.heartbeat(80.0 * side, command_deg=(80.0 if event == "normal" else 73.4) * side)
    w._poll()
    state = w.snapshot()
    if event in ("normal", "stale", "reversal"):
        assert not log and state.armed
        assert state.target_deg * side == pytest.approx(64.0 + 0.005 * (160.0 + 410.0 * 0.005))
        assert bool(writes) == (event != "reversal")
    else:
        assert log and not state.armed and not dev.armed and not writes
        if event == "counter":
            assert log == ["Reprise au volant"]
