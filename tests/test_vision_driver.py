from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from apex.control import Plan
from apex.supervision import Mode, Supervisor
from apex.types import Pose, Prediction
from apex.vision import VisualSignals
from apex.wheel import WheelState


def car(t=0.0):
    return Pose(t, np.zeros(3), np.eye(3), 0.0)


def camera(slot):
    rgb = np.zeros((256, 512, 3), np.uint8)
    rgb[:] = 65
    if slot is not None:
        y = 152 + (slot - 1) * 6
        rgb[y - 2 : y + 3, 254:259] = [(239, 181, 160), (255, 237, 192), (224, 255, 255)][slot]
    return rgb


def detector():
    return VisualSignals(
        dict(
            feature_level="test",
            beam=dict(level="test"),
            road_features=[
                dict(
                    id="A",
                    kind="light",
                    pos=[5.0, 0.0, 0.0],
                    dir=[1.0, 0.0],
                    lamp=[26.1, 0.0, 1.65],
                )
            ],
        )
    )


def test_lamp_depends_on_new_pixels_and_not_clock():
    d = detector()
    for i, slot, state in [
        (1, 0, "stop"),
        (2, 1, "alert"),
        (3, 0, "stop"),
        (4, 2, "stop"),
        (5, 2, "stop"),
        (6, 2, "go"),
    ]:
        result = d.observe(car(i * 0.05), camera(slot))
        assert result["source"] == "camera" and result["action"] == state
        assert d.observe(car(i * 0.05), camera(2))["action"] == state
    assert d.observe(car(1.0), camera(None))["action"] == "unknown"
    assert d.observe(car(10.0), camera(2))["action"] == "unknown"
    assert d.observe(car(11.0), None)["action"] == "unknown"


def test_map_supplies_stop_only_on_correct_level_and_approach():
    cfg = dict(
        feature_level="city",
        beam=dict(level="other"),
        road_features=[dict(id="A", kind="stop", pos=[5.0, 0.0, 0.0], dir=[1.0, 0.0])],
    )
    assert not VisualSignals(cfg).observe(car())
    cfg["beam"]["level"] = "city"
    d = VisualSignals(cfg)
    assert d.observe(car())["action"] == "briefStop"
    assert not d.observe(replace(car(), rotation=np.diag([-1.0, -1.0, 1])))


def drive():
    s = Supervisor(dict(wheel=dict(driver_override=True)))
    s.owned = True
    s.last_good = perf_counter()
    s.mode = Mode.AUTO
    s.plan = Plan(
        car(),
        Prediction(
            np.zeros((33, 3)),
            action=(0.0, -0.08),
            details=dict(speed=np.zeros(33), lead_prob=[0.1]),
        ),
    )
    return s


def test_gas_can_nudge_without_disengagement_and_brake_revokes():
    s = drive()
    w = WheelState(connected=True, throttle=0.6)
    s.driver_inputs(w)
    assert s.tick(car(), 0.02).throttle > 0 and s.planning
    s.driver_inputs(replace(w, brake=0.1))
    assert not s.planning and s.revoked.is_set()


def test_pedal_below_model_request_is_not_reported_as_driver_acceleration():
    s = drive()
    s.plan.action = (0.0, 1.0)
    s.driver_inputs(WheelState(connected=True, throttle=0.1))
    assert s.tick(car(), 0.02).throttle > 0 and s.status == "Suivi de la trajectoire"


def test_optional_follow_can_drive_without_l2_and_only_while_pedal_is_pressed():
    s = Supervisor(dict(wheel=dict(driver_override=True, allow_ffb=True)))
    wheel = WheelState(connected=True)
    s.toggle()
    s.service(None, SimpleNamespace(snapshot=lambda: wheel))
    assert s.owned and s.follow_g29 and not s.wait_follow
    s.mode, s.last_good, s.plan = Mode.AUTO, perf_counter(), drive().plan
    s.driver_inputs(replace(wheel, throttle=0.6))
    s.signals.observed = dict(id="s", source="camera", action="stop", pos=[40.0, 0.0, 0.0])
    assert s.tick(car(), 0.02).throttle > 0 and s.planning
    s.signals.observed["pos"] = [5.0, 0.0, 0.0]
    assert s.tick(car(), 0.02).throttle > 0
    s.driver_inputs(wheel)
    cmd = s.tick(car(), 0.02)
    assert cmd.throttle == 0 and cmd.brake > 0
    s.toggle()
    assert not s.planning


@pytest.mark.parametrize("block", ["waiting", "lead", "braking", "destination"])
def test_gas_cannot_override_driver_wait_lead_hard_braking_or_destination(block):
    s = drive()
    s.driver_inputs(WheelState(connected=True, throttle=1.0))
    if block == "waiting":
        s.advice.respond("Attends", car(), s.nav)
    elif block == "lead":
        s.plan.details["lead_prob"][0] = 0.45
    elif block == "braking":
        s.plan.action = (0.0, -0.5)
    else:
        s.nav.remaining = 5.0
    cmd = s.tick(car(), 0.02)
    assert cmd.throttle == 0 and cmd.brake > 0
    if block == "lead":
        assert "caméra" in s.pedal_block
        s.driver_inputs(WheelState(connected=True, throttle=0.0))
        s.tick(car(), 0.02)
        assert not s.pedal_block


@pytest.mark.parametrize(
    "distance,sigma,allow",
    [(25.0, 10.0, True), (9.0, 2.0, False), (25.0, 20.0, False), (25.0, -1.0, False)],
)
def test_pedal_uses_visual_range_without_launching_on_its_own(distance, sigma, allow):
    s = drive()
    s.plan.details.update(lead_prob=[0.78], lead_xy=[distance, 0.0], lead_xy_std=[sigma, 1.0])
    assert s.tick(car(), 0.02).throttle == 0.0
    s.driver_inputs(WheelState(connected=True, throttle=1.0))
    for _ in range(10):
        cmd = s.tick(car(), 0.02)
    assert (cmd.throttle > 0.0) == allow
    s.driver_inputs(WheelState(connected=True))
    assert s.tick(car(), 0.02).brake > 0.0


def test_pedal_room_accounts_for_approach_speed_and_frame_age():
    from apex.supervision import pedal_headroom

    details = dict(lead_prob=[0.8], lead_xy=[25.0, 0.0], lead_xy_std=[10.0, 1.0])
    assert pedal_headroom(details, 0.0, 0.0) > pedal_headroom(details, 2.0, 0.0) > 0.0
    assert pedal_headroom(details, 2.0, 0.0) > pedal_headroom(details, 2.0, 0.2)
    assert pedal_headroom(details, 5.0, 0.1) == 0.0


@pytest.mark.parametrize("demand", [-0.2, 0.0, 0.6])
def test_stop_sign_annotation_cannot_change_pedals_or_cancel_after_12s(demand):
    a, b = drive(), drive()
    b.signals.observed = dict(id="s", source="map", action="briefStop", pos=[5.0, 0.0, 0.0])
    for t in (0.0, 0.5, 1.1, 13.0, 16.0):
        for s in (a, b):
            s.plan = Plan(
                car(t),
                Prediction(
                    np.zeros((33, 3)),
                    action=(0.0, demand),
                    details=dict(speed=np.zeros(33), lead_prob=[0.1]),
                ),
            )
        expected = a.tick(car(t), 0.02)
        assert b.tick(car(t), 0.02) == expected
        assert b.planning and (expected.throttle > 0) == (demand > 0.0)
    for s in (a, b):
        s.driver_inputs(WheelState(connected=True, throttle=0.45))
        # Allow the pedal slew limiter to release the existing brake.
        commands = [s.tick(car(16.0), 0.02) for _ in range(6)]
        assert commands[-1].throttle > 0


def test_manual_steering_returns_gradually_and_l3_releases():
    s = drive()
    w = WheelState(connected=True, manual_steer=True, steering_deg=108.0)
    s.driver_inputs(w)
    cmd = s.tick(car(), 0.02)
    assert cmd.steering == pytest.approx(0.2) and s.planning and s.auto_angle == 0
    s.driver_inputs(replace(w, manual_steer=False, steering_deg=0.0))
    assert 0 < s.tick(car(), 0.02).steering < 0.2
    for _ in range(40):
        cmd = s.tick(car(), 0.02)
    assert cmd.steering == 0 and s.planning
    s.toggle()
    assert s.revoked.is_set() and not s.planning


def test_rate_from_bench_limited_by_vehicle_and_reduced_before_tracking_cut():
    s = drive()
    s.position_follow = True
    w = WheelState(connected=True, armed=True, steering_deg=80.0, target_deg=82.0)
    s.driver_inputs(w)
    assert s.tracker.rate * s.steering_lock == pytest.approx(31.0)
    s.driver_inputs(replace(w, target_deg=75.0))
    assert 0 < s.tracker.rate * s.steering_lock < 10
    s.driver_inputs(replace(w, armed=False))
    assert s.tracker.rate == s.nominal_rate
