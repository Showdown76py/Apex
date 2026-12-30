from types import SimpleNamespace

import numpy as np
import pytest

from apex.supervision import Supervisor
from apex.types import Pose
from apex.vision import VisualSignals
from apex.wheel import Observer
from scripts.replay_wheel import VirtualWheel


def pose(x=0.0, speed=0.0, t=0.0):
    return Pose(t, np.array([x, 0.0, 0.0]), np.eye(3), speed)


def test_armed_session_cannot_drive_before_button_release():
    from time import perf_counter

    from apex.control import Plan
    from apex.supervision import Mode
    from apex.types import Prediction

    s = Supervisor(dict(require_follow=True, realtime=True))
    s.engage()
    s.service(
        None,
        SimpleNamespace(
            snapshot=lambda: SimpleNamespace(
                fault="", interlock="", brake=0.0, throttle=0.0, connected=True, steering_deg=0.0
            )
        ),
    )
    s.last_good = perf_counter()
    s.mode = Mode.AUTO
    s.plan = SimpleNamespace(t=0.0)
    for _ in range(10):
        cmd = s.tick(pose(), 0.02)
        assert cmd.throttle == 0 and cmd.brake > 0 and s.wait_follow
    old = s.history_epoch
    s.follow_ready = True
    cmd = s.tick(pose(t=0.05), 0.02)
    assert cmd.throttle == 0 and not s.wait_follow and s.history_epoch == old
    pred = Prediction(np.zeros((33, 3)), action=(0.0, 1.0), details=dict(speed=np.zeros(33)))
    for t in (0.0, 0.05):
        s.plan = Plan(pose(t=t), pred)
        cmd = s.tick(pose(t=0.06), 0.02)
        assert cmd.throttle == 0 and cmd.brake > 0
    for t in (0.1, 0.15, 0.2):
        s.plan = Plan(pose(t=t), pred)
        cmd = s.tick(pose(t=t + 0.01), 0.05)
    assert cmd.throttle > 0 and not cmd.brake


def test_virtual_demo_has_no_force_api_and_cancels_on_input():
    observer = Observer()
    observer.device = dev = VirtualWheel()
    assert not hasattr(observer, "arm") and not hasattr(observer, "pulse")
    dev.sample.brake = dev.sample.throttle = 0.5
    observer.read()
    dev.sample.brake = dev.sample.throttle = 0.0
    observer.read()
    dev.sample.brake = 0.07
    with pytest.raises(OSError):
        observer.read()
    assert not dev.pulses


@pytest.mark.usefixtures("local_signal_map")
def test_map_has_geometry_only_and_unobserved_lights_stay_unknown():
    import json
    from pathlib import Path

    config = json.loads(Path("configs/city.json").read_text(encoding="utf-8"))
    d = VisualSignals(config)
    assert len(d.features) > 300
    assert all(set(f) <= {"id", "kind", "pos", "dir", "lamp"} for f in d.features)
    f = next(f for f in d.features if f["kind"] == "light" and "lamp" not in f)
    x, y = np.array(f["dir"]) / np.linalg.norm(f["dir"])
    rot = np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]])
    p = Pose(0.0, np.array(f["pos"]) - rot[:, 0] * 3.0, rot, 0.0)
    observed = d.observe(p, np.zeros((256, 512, 3), np.uint8))
    assert observed["id"] == f["id"] and observed["action"] == "unknown"
    assert observed["source"] == "camera" and "levels" not in observed


@pytest.mark.parametrize("heading", [0.0, 0.9, -1.7])
@pytest.mark.parametrize("side", [-1, 1])
def test_navigation_is_independent_of_location_and_never_steers(heading, side):
    from time import perf_counter

    from apex.control import Plan
    from apex.supervision import Mode
    from apex.types import Prediction

    x, y = np.cos(heading), np.sin(heading)
    rot = np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]])
    p = Pose(0.0, np.array([210.0, -853.0, 31.0]), rot, 2.0)
    points = p.world(np.array([[12.0, 0.0, 0.0], [12.0, side * 40.0, 0.0]]))
    roads = SimpleNamespace(points=points, nearest=lambda *_: (0, 0.0))
    s = Supervisor({}, roads)
    s.nav.route = [0, 1]
    s.nav.update(p)
    assert s.nav.desire(p) == (1 if side > 0 else 2)
    s.owned, s.mode, s.last_good = True, Mode.AUTO, perf_counter()
    s.plan = Plan(
        p,
        Prediction(
            np.zeros((33, 3)),
            action=(0.0, 0.4),
            details=dict(speed=np.full(33, 2.0), lead_prob=[0.05]),
        ),
    )
    assert s.tick(p, 0.05).steering == 0.0


def test_accumulated_contact_over_multiple_camera_ticks_halts():
    from apex.supervision import Mode

    s = Supervisor({})
    s.owned, s.mode = True, Mode.AUTO
    for damage in (0.0, 0.03, 12.6, 31.65):
        s.check_damage(damage)
    assert s.mode == Mode.FAULT and not s.planning


@pytest.mark.parametrize("radius", [-30.0, -12.0, 12.0, 30.0])
def test_path_preview_uses_model_geometry_and_not_turn_labels(radius):
    from apex.control import preview_curvature

    d = np.linspace(0, 20, 33)
    points = np.column_stack(
        (radius * np.sin(d / radius), radius * (1.0 - np.cos(d / radius)), d * 0)
    )
    k = preview_curvature(points, 0, 3.0, 2.81)
    assert k == pytest.approx(1 / radius, rel=0.01)
    assert preview_curvature(points[:2], 0, 3.0, 2.81) is None
    assert preview_curvature(-points, 0, 3.0, 2.81) is None


def test_calibrated_brake_gain_does_not_weaken_stop_or_overspeed_braking():
    from apex.control import Tracker

    t = Tracker(brake_gain=18.0)
    t.acceleration = -0.9
    assert t.spring_control(5.0, (0.0, -0.9), 0.05, 10.0, None).brake == pytest.approx(0.05)
    assert t.spring_control(5.0, (0.0, -0.9), 0.05, 4.0, None).brake == pytest.approx(0.2)
    assert t.spring_control(5.0, (0.0, 1.0), 0.05, 0.0, None).brake >= 0.28


@pytest.mark.parametrize("turn", [None, "left", "right"])
def test_navigation_cannot_impose_an_intersection_speed(turn):
    from time import perf_counter

    from apex.control import Plan
    from apex.supervision import Mode
    from apex.types import Prediction

    p = pose(speed=7.0)
    s = Supervisor(dict(tracker=dict(path_feedback=True)))
    s.owned, s.mode, s.last_good = True, Mode.AUTO, perf_counter()
    s.nav.next_turn, s.nav.turn_distance = turn, 3.0
    points = np.column_stack((np.linspace(0, 40, 33), np.zeros((33, 2))))
    s.plan = Plan(
        p,
        Prediction(
            points, action=(0.0, 0.6), details=dict(speed=np.full(33, 7.0), lead_prob=[0.05])
        ),
    )
    cmd = s.tick(p, 0.05)
    assert cmd.target > p.speed and cmd.throttle > 0 and cmd.brake == 0
    assert s.tracker.curve_speed is None


@pytest.mark.parametrize("radius", [12.0, 30.0, -12.0, -30.0])
def test_same_predicted_radius_sets_same_speed_in_both_directions(radius):
    from apex.control import Plan, Tracker
    from apex.types import Prediction

    p = pose(speed=5.0)
    arc = np.linspace(0, 20, 33) / radius
    points = np.column_stack((np.sin(arc), 1.0 - np.cos(arc), arc * 0)) * radius
    plan = Plan(p, Prediction(points, action=(0.0, 0.1), details=dict(speed=np.full(33, 5.0))))
    tracker = Tracker(path_feedback=True, lateral_accel_m_s2=3.0)
    cmd = tracker.update(p, plan, 0.05, 0.205)
    assert tracker.curve_speed == pytest.approx(np.sqrt(3 * abs(radius)), rel=0.01)
    assert cmd.steering * radius > 0


@pytest.mark.parametrize("radius", [-22.0, 22.0])
@pytest.mark.parametrize("speed", [2.0, 4.0, 6.5])
def test_visual_arc_is_not_diluted_by_a_speed_error(radius, speed):
    from apex.control import Plan, Tracker
    from apex.types import Prediction

    # The acceleration head corresponds to a much slower car. The geometry
    # of the path in metres is the same at every speed.
    p = pose(speed=speed)
    arc = np.linspace(0, 15, 33) / radius
    points = np.column_stack((np.sin(arc), 1.0 - np.cos(arc), arc * 0)) * radius
    plan = Plan(p, Prediction(points, action=(-1.0 / radius, 0.1), details=dict(speed=np.ones(33))))
    tracker = Tracker(path_feedback=True)
    for _ in range(40):
        cmd = tracker.update(p, plan, 0.025, 0.205)
    assert cmd.steering == pytest.approx(np.arctan(2.81 / radius) / tracker.lock, rel=0.01)


def test_visual_fit_uses_interior_and_ignores_duplicate_points():
    from apex.control import preview_curvature

    points = np.column_stack((np.arange(12.0), np.zeros((12, 2))))
    points[2:5, 1] = (0.08, 0.18, 0.24)
    k = preview_curvature(points, 0, 3.2, 2.81)
    assert k > 0
    duplicated = np.insert(points, 3, points[3], axis=0)
    assert preview_curvature(duplicated, 0, 3.2, 2.81) == pytest.approx(k)


def test_short_visual_plan_still_uses_springbok_action():
    from apex.control import Plan, Tracker
    from apex.types import Prediction

    p = pose(speed=4.0)
    plan = Plan(
        p, Prediction(np.zeros((33, 3)), action=(0.4, -0.1), details=dict(speed=np.zeros(33)))
    )
    tracker = Tracker(path_feedback=True)
    cmd = tracker.update(p, plan, 0.05, 0.205)
    assert cmd.steering < 0 and tracker.curve_speed is None


@pytest.mark.parametrize("disturbance", [0.9, -0.4, -1.6])
def test_brake_observer_cancels_creep_or_drag_without_throttle(disturbance):
    from apex.control import Tracker

    tracker = Tracker(brake_gain=18.0, brake_feedback=True)
    speed, actual = 6.0, 0.0
    for _ in range(150):
        pedal = tracker.braking_pedal(speed, -0.8, 0.01, actual)
        assert pedal <= 0
        actual = -pedal
        accel = disturbance - 18.0 * actual
        speed += accel * 0.01
    assert accel == pytest.approx(min(disturbance, -0.8), abs=0.02)
    assert tracker.braking_pedal(speed, 0.2, 0.01, actual) == 0.0
    assert tracker.brake_bias == 0.0 and tracker.braking_speed is None


def test_braking_observer_does_not_override_model_hold_or_rearm():
    from apex.control import Tracker

    tracker = Tracker(brake_gain=18.0, brake_feedback=True)
    for _ in range(60):
        cmd = tracker.spring_control(1.6, (0.0, -0.9), 0.02, 10.0, None, applied_brake=0.05)
    assert cmd.brake > 0.09 and cmd.throttle == 0.0
    cmd = tracker.spring_control(0.1, (0.0, 0.0), 0.02, 10.0, None, applied_brake=0.1)
    assert cmd.brake >= 0.28 and not cmd.throttle
    assert tracker.brake_bias == 0.0 and tracker.braking_speed is None
    tracker.braking_pedal(1.6, -0.9, 0.02, 0.05)
    tracker.stop(0.02, "disarmed")
    assert tracker.braking_speed is None
    assert tracker.braking_pedal(1.6, -0.9, 0.02, None) == pytest.approx(-0.05)


@pytest.mark.parametrize("grade,demand", [(0.115, -0.48), (0.19, -0.98), (0.23, -0.74)])
def test_rolling_hill_deceleration_tracks_model_with_gear_drag(grade, demand):
    from apex.control import Tracker

    tracker = Tracker(grade_compensation=True)
    tracker.acceleration = demand
    v, dt = 10.0, 0.02
    # Independent approximation of the drivetrain with a 200 ms delay.
    history = [0.0] * 10
    for _ in range(225):
        cmd = tracker.spring_control(v, (0.0, demand), dt, 14.0, None, grade=grade)
        history.append(cmd.throttle)
        accel = 8.6 * history.pop(0) - 0.57 - 9.81 * grade - 18.0 * cmd.brake
        v += accel * dt
        assert cmd.target < v + 0.1 and not (cmd.throttle and cmd.brake)
    assert accel == pytest.approx(demand, abs=0.08)
    assert 0.0 < v < 10.0
    assert cmd.throttle > 0.0
    # No torque for a stronger deceleration, a stopped car or an overspeed.
    tracker.acceleration = -3.0
    assert not tracker.spring_control(v, (0.0, -3.0), dt, 14.0, None, grade=grade).throttle
    assert tracker.uphill_speed is None
    assert tracker.spring_control(0.1, (0.0, 0.0), dt, 14.0, None, grade=grade).brake > 0.0
    assert tracker.spring_control(8.0, (0.0, 2.0), dt, 6.0, None, grade=grade).brake > 0.0


def test_grade_feedback_cleared_on_stop_and_continuous_on_flat_ground():
    from apex.control import Tracker

    t = Tracker(grade_compensation=True)
    assert t.uphill_pedal(6.0, 1.0, 1.0e-9, 0.02, 12.0) == pytest.approx(1.0 / 4.5 + 0.035)
    t.uphill_pedal(5.9, 0.2, 0.2, 0.02, 12.0)
    assert t.uphill_error > 0.0
    t.stop(0.02, "disarmed")
    assert t.uphill_speed is None and t.uphill_error == 0.0
    assert t.uphill_pedal(0.0, -0.1, 0.22, 0.02, 12.0) is None
