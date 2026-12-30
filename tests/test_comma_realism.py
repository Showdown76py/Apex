"""CPU-only checks of the Springbok controller against openpilot v1.0."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from apex.control import Plan, Rejected, Tracker
from apex.spring import MODEL_DT, T, decode
from apex.supervision import Mode, Supervisor
from apex.types import Pose, Prediction


def pose(t, speed=5.0):
    return Pose(t, np.zeros(3), np.eye(3), speed)


def prediction(lon, yaw_rate=None, lateral=0.3):
    details = dict(speed=np.full(33, 10.0), lead_prob=[0.05])
    if yaw_rate is not None:
        details["yaw_rate"] = yaw_rate
    return Prediction(
        np.column_stack((T * 10, T * 0, T * 0)), action=(lateral, lon), details=details
    )


def test_curve_speed_matches_pinned_openpilot_including_recovery(monkeypatch, openpilot_checkout):
    # Import the pure planner helper. No modeld process, GPU or car interface.
    monkeypatch.syspath_prepend(str(openpilot_checkout))
    from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
    from openpilot.selfdrive.modeld.constants import Plan as Fields

    reference = CurveSpeed(MODEL_DT)
    tracker = Tracker()
    raw = np.zeros((1, 33, 15))
    raw[0, :, Fields.VELOCITY.start] = 10.0
    # Yaw angle is intentionally unrelated to its derivative.
    raw[0, :, Fields.T_FROM_CURRENT_EULER.stop - 1] = 0.7
    parsed = dict(
        plan=raw,
        action=np.array([[0.0, 0.3, 5.0, 6.0]]),
        lane_lines=np.zeros((1, 4, 33, 2)),
        lane_lines_prob=np.zeros((1, 8)),
        road_edges=np.zeros((1, 2, 33, 2)),
        lead_prob=np.zeros((1, 3)),
        desire_state=np.zeros((1, 8)),
    )
    rate = raw[0, :, Fields.ORIENTATION_RATE.stop - 1]
    reference_model = SimpleNamespace(
        position=SimpleNamespace(t=T),
        velocity=SimpleNamespace(x=raw[0, :, 3]),
        orientationRate=SimpleNamespace(z=rate),
    )
    # Threshold crossings of either sign. t[24] < 6 s, t[25] > 6 s.
    for i, omega in enumerate([0.279] + [0.28] * 14 + [-0.35] * 10 + [0.0] * 24):
        rate[24], rate[25] = omega, 1.0
        p = pose(i * MODEL_DT)
        plan = Plan(p, decode(parsed, 0, 0, i + 1, 1.85))
        assert plan.details["yaw_rate"][24] == omega
        expected = reference.update(reference_model, roll=0.0)
        for _ in range(5):
            cmd = tracker.update(p, plan, 0.01, 0.205)
            assert tracker.curve_offset == pytest.approx(expected)
        if i == 22:
            assert expected == -0.5 and cmd.brake > 0 and not cmd.throttle
    assert tracker.curve_offset == 0.0 and cmd.throttle > 0


@pytest.mark.parametrize("bad_rate", [np.full(33, np.nan), np.zeros(32), np.zeros((33, 1))])
def test_invalid_yaw_rate_rejected_and_old_plans_have_no_extra_braking(bad_rate):
    with pytest.raises(Rejected, match="lacet"):
        Plan(pose(0.0), prediction(1.0, bad_rate))
    tracker = Tracker()
    for i, rate in enumerate([np.ones(33), None]):
        p = pose(i * MODEL_DT)
        tracker.update(p, Plan(p, prediction(1.0, rate)), 0.01, 0.205)
        assert tracker.curve_offset == pytest.approx(-0.025 if i == 0 else 0.0)


def test_longitudinal_smoothing_tracks_image_time_not_number_of_commands():
    tracker = Tracker()
    expected = 0.0
    last = -0.05
    for stamp, raw, ticks in [(0.0, 0.9, 2), (0.05, 0.6, 9), (0.13, -0.3, 6), (0.20, -0.9, 11)]:
        p = pose(stamp)
        plan = Plan(p, prediction(raw))
        expected += (1.0 - np.exp(-(stamp - last) / 0.3)) * (raw - expected)
        for i in range(ticks):
            tracker.update(pose(stamp + i * 0.004), plan, 0.004, 0.205)
            assert tracker.acceleration == pytest.approx(expected)
        last = stamp


def test_model_hold_keeps_steering_and_filter_until_model_requests_motion():
    tracker = Tracker()
    tracker.spring_control(1.0, (-4.0, 0.8), 0.05, 14.0, None)
    steering, curvature = tracker.steering, tracker.curvature
    assert steering > 0 and curvature == pytest.approx(np.tan(tracker.lock) / tracker.wheelbase)
    # should_stop uses raw acceleration before smoothing.
    cmd = tracker.spring_control(0.29, (4.0, 0.099), 0.05, 14.0, None)
    assert tracker.acceleration > 0.1 and cmd.brake > 0 and not cmd.throttle
    for _ in range(300):
        cmd = tracker.spring_control(0.0, (4.0, -0.119), 0.05, 14.0, None)
        assert cmd.brake > 0 and not cmd.throttle and cmd.steering == steering
        assert tracker.curvature == curvature
    assert tracker.acceleration == pytest.approx(-0.119)
    for _ in range(6):
        cmd = tracker.spring_control(0.0, (4.0, 0.8), 0.05, 14.0, None)
    assert cmd.steering == steering and cmd.throttle > 0 and not cmd.brake
    assert tracker.stop(0.02, "fault", emergency=True).brake == 1.0
    assert tracker.steering < steering and tracker.curvature == 0.0


def test_driver_throttle_never_leaks_into_autonomous_filter():
    tracker = Tracker()
    for _ in range(20):
        cmd = tracker.spring_control(1.0, (0.0, -0.2), 0.05, 14.0, None, start=1.5)
        assert cmd.throttle > 0 and tracker.acceleration < 0
    cmd = tracker.spring_control(1.0, (0.0, -0.2), 0.05, 14.0, None)
    assert cmd.throttle == 0 and cmd.brake > 0


@pytest.mark.parametrize("speed", [0.0, 5.0])
def test_display_and_simulator_objects_cannot_change_vehicle_commands(speed):
    clear, annotated = Supervisor({}), Supervisor({})
    for s in (clear, annotated):
        s.owned, s.mode, s.last_good = True, Mode.AUTO, perf_counter()
    # A hypothetical car on the exact path used to activate emergency braking.
    annotated.objects = [[2.0, 0.0, 0.0]]
    for i, state in enumerate(["stop", "unknown", "alert", "go", "briefStop"] * 5):
        p = pose(i * MODEL_DT, speed)
        annotated.signals.observed = dict(
            id="L",
            action=state,
            pos=[5.0, 0.0, 0.0],
            source="map" if state == "briefStop" else "camera",
        )
        for s in (clear, annotated):
            s.plan = Plan(p, prediction(0.8 if i < 10 else -0.5))
        cmd = clear.tick(p, MODEL_DT)
        assert annotated.tick(p, MODEL_DT) == cmd
        if i == 0:
            assert cmd.throttle > 0
    assert cmd.brake > 0 and not cmd.throttle
