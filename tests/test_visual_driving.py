"""Controller invariants, independent of any scenario, identifier or world position."""

import math
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from apex.control import ElectricDrive, finish_steering, tangent_entry
from apex.guidance import TurnWindow
from apex.navigation import Junction, Navigator, Section
from apex.types import Pose
from scripts.audit_stops import boards


def pose(x=0.0, t=0.0, speed=5.0):
    return Pose(t, np.array([x, 0.0, 0.0]), np.eye(3), speed)


def road(origin=(0.0, 0.0), heading=0.0, length=20.0, radius=3.0):
    return Section(
        np.array(origin),
        np.array([math.cos(heading), math.sin(heading)]),
        length,
        radius,
        False,
        (1, 0),
    )


def test_drive_inverse_and_no_propulsion_at_rest():
    drive = ElectricDrive(4.0, 72.0, 0.17, 0.00025)
    for speed in [6.0, 18.0, 30.0]:
        for slope in [-0.05, 0.0, 0.07]:
            for demand in [-2.0, 0.0, 1.0]:
                u = drive.pedal(speed, demand, slope, 12.0)
                assert u * (
                    min(4.0, 72.0 / speed) if u > 0 else 12.0
                ) - 9.81 * slope - 0.17 - 0.00025 * speed**2 == pytest.approx(demand)
    assert drive.pedal(0.0, 0.0, 0.08, 12.0) == 0.0
    with pytest.raises(ValueError):
        replace(drive, power=0.0)


def panel(stripe=False):
    a = np.zeros((256, 512, 3), np.uint8)
    points = [
        [int(360 + 32 * math.cos(t)), int(100 + 32 * math.sin(t))]
        for t in (np.arange(8) + 0.5) * np.pi / 4.0
    ]
    cv2.fillConvexPoly(a, np.array(points), (220, 20, 20))
    if stripe:
        a[92:108, 336:384] = 255
    else:
        text = np.zeros((60, 180), np.uint8)
        cv2.putText(text, "STOP", (2, 48), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 5, cv2.LINE_AA)
        a[88:112, 334:386][cv2.resize(text[:54, :163], (52, 24)) > 100] = 245
    return a


def test_reject_stripe_and_accept_word_in_rgb():
    assert not list(boards(panel(True)))
    assert len(list(boards(panel()))) == 1


def test_italy_uses_model_and_static_geometry_without_sign_rules():
    import json
    from pathlib import Path

    from apex.supervision import Supervisor

    cfg = json.loads((Path(__file__).parents[1] / "configs/italy.json").read_text())
    s = Supervisor(cfg)
    assert s.tracker.model_path and not s.tracker.virtual_rack
    assert s.tracker.route_fit_enabled
    assert s.tracker.lateral_source == "action"
    assert not s.engage_from_plan and not s.tracker.standard_accel
    assert not s.tracker.path_feedback and not s.tracker.lane_feedback
    assert not s.intent.feedback and s.intent.enabled
    assert "visual_stop_diameter_m" not in cfg
    assert not hasattr(s, "sign_approach")


@pytest.mark.parametrize("side", [-1, 1])
def test_model_path_is_independent_of_route_labels_and_road_geometry(side):
    from apex.control import Plan, Tracker
    from apex.spring import T
    from apex.types import Prediction

    p = pose(speed=4.0)
    theta = T * p.speed / 12.0
    arc = np.column_stack((12.0 * np.sin(theta), side * 12.0 * (1.0 - np.cos(theta)), T * 0.0))
    details = dict(speed=[p.speed] * len(T))

    def run(label, **kwargs):
        tracker = Tracker(model_path=True)
        tracker.virtual_rack = True
        pred = Prediction(arc, action=(side * 0.3, 0.4), details=dict(details, desire=label))
        plan = Plan(p, pred)
        for _ in range(10):
            cmd = tracker.update(p, plan, 0.02, 0.2, **kwargs)
        assert side * cmd.steering > 0.0 and cmd.throttle > 0.0
        return cmd

    assert run("none") == run("turnLeft", sections=[object()], junction=object(), corridor=object())
    with pytest.raises(ValueError):
        Tracker(model_path=True, path_feedback=True)


@pytest.mark.parametrize("side", [-1, 1])
def test_direct_steering_keeps_the_action_when_the_path_bends_early(side):
    from apex.control import Plan, Tracker
    from apex.spring import T
    from apex.types import Prediction

    p = pose(speed=4.0)
    theta = T * p.speed / 12.0
    arc = np.column_stack((12.0 * np.sin(theta), side * 12.0 * (1.0 - np.cos(theta)), T * 0.0))
    pred = Prediction(arc, action=(side * 0.3, 0.4), details=dict(speed=[p.speed] * len(T)))
    tracker = Tracker(model_path=True, lateral_source="action", route_fit_enabled=True)
    cmd = tracker.update(p, Plan(p, pred), 0.02, 0.2, road=[])
    assert cmd.steering * side < 0
    assert tracker.visual_mix["path_k"] * side > 0
    assert tracker.visual_mix["path_weight"] == 0.0
    assert tracker.curvature == pytest.approx(-side * tracker.lateral_jerk * 0.02 / p.speed**2)


@pytest.mark.parametrize("side", [-1, 1])
def test_requested_lane_change_releases_and_restores_map_centering(side):
    from apex.control import Plan, Tracker
    from apex.spring import T
    from apex.types import Prediction

    p = pose(speed=20.0)
    xyz = np.column_stack((p.speed * T, T * 0, T * 0))
    pred = Prediction(xyz, action=(-side * 0.5, 0.0), details=dict(speed=[p.speed] * len(T)))
    tracker = Tracker(model_path=True, lateral_source="action", route_fit_enabled=True)
    lane = road((0, -side * 1.0), radius=1.75, length=100.0)
    for changing in (False, True, False):
        # Give the jerk limiter time to unwind the previous steering request.
        for _ in range(20):
            tracker.update(p, Plan(p, pred), 0.02, 0.2, road=[lane], changing_lane=changing)
        mix = tracker.visual_mix
        assert ("map_k" in mix) != changing
        if changing:
            assert side * tracker.curvature > 0
        else:
            assert side * mix["combined_k"] < 0


@pytest.mark.parametrize("side", [-1, 1])
def test_action_map_correction_waits_for_the_bend_to_reach_the_preview(side):
    from apex.control import Tracker
    from apex.trajectory import preview_distance

    p = pose()
    tracker = Tracker(model_path=True, lateral_source="action", route_fit_enabled=True)
    base = tracker.wheelbase
    distance = preview_distance(p.speed, base)
    start = math.sqrt(distance * (distance + base)) + 0.01
    edges = [road(length=start), road((start, 0.0), side * math.pi / 3)]

    def request(car):
        return tracker._model_lateral(car, np.zeros((33, 3)), 0, car.speed, 0.0, edges, False)

    assert request(p) == pytest.approx(0.0)
    assert side * request(pose(x=base)) < 0.0
    assert side * request(pose(speed=2 * p.speed)) < 0.0


@pytest.mark.parametrize("side", [-1, 1])
def test_confirmed_bend_can_overcome_opposing_lane_centering(side):
    from apex.trajectory import preview_distance, route_fit

    p = pose(speed=2.0)
    edges = [road((0, -side * 1.8), length=5), road((5, -side * 1.8), side * math.pi / 2)]
    action = side * 0.1

    def request(path):
        k, weight, _ = route_fit(
            p, edges, action, 2.7, distance=preview_distance(p.speed, 2.7), path_k=path
        )
        return side * (k + weight * (action - k))

    assert request(action) > 0
    assert request(-action) == pytest.approx(request(None))
    assert request(action) > request(None)


@pytest.mark.parametrize("side", [-1, 1])
def test_bend_relaxes_centering_only_for_a_matching_visual_request(side):
    from apex.trajectory import preview_distance, route_fit

    p = pose(speed=2.5)
    base = 2.7
    distance = preview_distance(p.speed, base)
    offset = -side * 0.5

    def fitted(length, turn, visual=side * 0.07, split=False):
        edges = [road((0, offset), length=length)]
        if split:
            edges = [road((0, offset), length=2), road((2, offset), length=length - 2)]
        edges.append(road((length, offset), turn))
        k, weight, _ = route_fit(p, iter(edges), visual, base, distance=distance)
        return side * (k + weight * (visual - k))

    bend = side * math.pi / 2
    straight = fitted(7, 0)
    assert fitted(7, -bend) == pytest.approx(straight)
    assert fitted(20, bend) == pytest.approx(straight)
    assert straight < fitted(9, bend) < fitted(7, bend) <= 0.07
    assert fitted(7, bend, split=True) == pytest.approx(fitted(7, bend))
    assert fitted(7, bend, 0) == pytest.approx(fitted(7, 0, 0))
    assert fitted(7, bend, side * 1e-8) == pytest.approx(fitted(7, bend, 0), abs=1e-7)


def test_static_fit_is_continuous_across_subdivisions_and_respects_visual_agreement():
    from apex.control import route_fit

    p = pose(speed=3.0)
    straight = road()
    split = [road(length=6.0), road((6.0, 0.0))]
    assert route_fit(p, iter(split), 0.0, 2.7) == (0.0, 1.0, 0.0)
    assert route_fit(p, split, 0.2, 2.7) == pytest.approx(route_fit(p, [straight], 0.2, 2.7))
    small = route_fit(p, split, 0.01, 2.7)
    big = route_fit(p, split, 0.2, 2.7)
    assert 0.0 < big[1] < small[1] < 1.0
    assert route_fit(p, [], 0.2, 2.7) is None
    assert route_fit(p, [road(length=2.0)], 0.2, 2.7) is None
    assert route_fit(p, [road(heading=math.pi)], 0.2, 2.7) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_static_fit_is_continuous_across_a_change_of_road_width(side):
    from apex.control import route_fit

    front = 2.0 * 2.7
    edges = [
        road(length=front, radius=2.0),
        replace(road((front, 0.0), side * math.pi / 2), lanes=(1, 1), two_way=True),
    ]

    def fitted(x):
        k, w, _ = route_fit(pose(x=x, speed=0.0), edges, 0.04 * side, 2.7)
        return k + w * (0.04 * side - k)

    # Moving the preview centre a millimetre past the corner should not
    # switch between two unrelated steering targets.
    assert abs(fitted(0.001) - fitted(-0.001)) < 0.001
    assert abs(fitted(1.0) - fitted(-1.0)) > 0.01


def test_static_fit_uses_the_direction_of_traffic_and_is_symmetric():
    from apex.control import route_fit

    lane = replace(road(), lanes=(1, 1), two_way=True)
    right = route_fit(pose(), [lane], 0.0, 2.7)
    left = route_fit(pose(), [lane], 0.0, 2.7, True)
    assert right[0] < 0.0 < left[0]
    assert np.allclose(right, (-left[0], left[1], -left[2]))
    assert route_fit(pose(), [replace(lane, lanes=(0, 0))], 0.0, 2.7) == right


def test_divided_road_tracks_the_lane_preferred_by_vision_without_picking_a_side_at_a_tie():
    from apex.control import route_fit

    p = pose(speed=20.0)
    dual = replace(road(length=90.0, radius=3.5), lanes=(2, 0))

    def target(y):
        q = (2.0 * 2.7) ** 2 + (1.35 * p.speed) ** 2
        visual = 2.0 * y / q
        k, w, _ = route_fit(p, [dual], visual, 2.7)
        return 0.5 * q * (k + w * (visual - k))

    assert target(0.0) == pytest.approx(0.0)
    assert target(-0.75) < -0.75 and target(0.75) > 0.75
    assert target(-1.75) == pytest.approx(-1.75, abs=0.01)
    assert target(0.75) == pytest.approx(-target(-0.75))
    assert abs(target(0.00001)) < 0.001


def test_static_fit_never_releases_the_network_hold_or_creates_a_plan():
    from apex.control import Plan, Tracker
    from apex.types import Prediction

    with pytest.raises(ValueError):
        Tracker(route_fit_enabled=True)
    p = pose(speed=0.0)
    tracker = Tracker(model_path=True, route_fit_enabled=True)
    plan = Plan(
        p, Prediction(np.zeros((33, 3)), action=(0.5, -0.1), details=dict(speed=[0.0] * 33))
    )
    for edge in (road(), road(heading=0.6), road(heading=-0.6)):
        cmd = tracker.update(p, plan, 0.02, 0.2, road=[edge])
        assert cmd.brake and not cmd.throttle and not cmd.steering


def test_model_path_pedals_ignore_turn_threshold_and_external_vehicle_distance():
    from apex.control import Plan, Tracker
    from apex.spring import T
    from apex.types import Prediction

    def run(yaw_rate, gap):
        tracker = Tracker(model_path=True, route_fit_enabled=True)
        p = pose(speed=7.0)
        path = np.column_stack((T * p.speed, T * 0.0, T * 0.0))
        details = dict(speed=[p.speed] * len(T), yaw_rate=[yaw_rate] * len(T))
        plan = Plan(p, Prediction(path, action=(0.0, 0.5), details=details))
        cmd = tracker.update(p, plan, 0.02, 0.2, gap=gap, road=[road()])
        assert tracker.curve_offset == 0.0 and cmd.throttle > 0.0
        return cmd

    assert run(0.5, 1.0) == run(0.0, None)


@pytest.mark.parametrize("side", [-1, 1])
def test_unwind_releases_map_correction_without_countersteering(side):
    from apex.control import Tracker

    p = pose(speed=5.0)
    lane = road((0, side * 2.0), radius=1.75, length=60.0)
    tracker = Tracker(model_path=True, lateral_source="action", route_fit_enabled=True)
    tracker.virtual_rack = True

    def request(rack):
        tracker._model_lateral(p, np.zeros((33, 3)), 0, p.speed, 0, iter([lane]), False, rack)
        return side * tracker.visual_mix["combined_k"]

    original = request(0)
    assert 0 <= request(side * 0.6) < original
    assert request(-side * 0.6) == pytest.approx(original)
    tracker.virtual_rack = False
    assert request(side * 0.6) == pytest.approx(original)


@pytest.mark.parametrize("side", [-1, 1])
def test_bend_braking_uses_measured_rack_and_future_yaw(side):
    from apex.control import Plan, Tracker
    from apex.spring import T
    from apex.types import Prediction

    p = pose(speed=12.0)
    path = np.column_stack((p.speed * T, 0 * T, 0 * T))
    tracker = Tracker(model_path=True, openpilot_cruise=True)
    tracker.virtual_rack = True

    def command(rack, yaw):
        tracker.reset()
        details = dict(speed=[p.speed] * len(T), yaw_rate=yaw)
        plan = Plan(p, Prediction(path, action=(0, 1), details=details))
        for _ in range(25):
            cmd = tracker.update(p, plan, 0.02, 0.2, measured_rack=rack)
        return cmd

    assert command(0, T * 0).throttle > 0
    assert command(side * 0.5, T * 0).brake > 0
    assert command(0, np.where(T > 1, side * 0.7, 0)).brake > 0
    assert command(0, np.where(T > 6, side * 0.7, 0)).throttle > 0


def test_virtual_rack_requires_no_physical_access():
    from apex.supervision import Supervisor

    cfg = dict(tracker=dict(model_path=True), web_drive=True, wheel=dict(enabled=False))
    assert Supervisor(cfg).tracker.virtual_rack
    for field in ("enabled", "required", "allow_ffb"):
        assert not Supervisor(dict(cfg, wheel=cfg["wheel"] | {field: True})).tracker.virtual_rack


@pytest.mark.parametrize("lock", [510.0, 560.0])
@pytest.mark.parametrize("smooth", [0.0, 0.05])
def test_web_steering_limits_both_directions_in_simulation_time(lock, smooth):
    from apex.supervision import Supervisor

    sup = Supervisor(
        dict(
            tracker=dict(model_path=True, steering_smoothing_s=smooth),
            web_drive=True,
            wheel=dict(enabled=False),
            steering_deg_s=250.0,
        )
    )
    sup.steering_lock = lock
    sup.driver_inputs(None)
    tracker = sup.tracker
    assert tracker.virtual_rack
    rates = []
    for request in (1.0, -1.0, 0.0):
        for dt in [0.005, 0.021, 0.05, 0.012] * 60:
            previous = tracker.steering
            tracker.steering = tracker._steering_command(request, dt)
            rates.append(lock * (tracker.steering - previous) / dt)
    assert max(rates) == pytest.approx(250.0)
    assert min(rates) == pytest.approx(-250.0)


def test_virtual_rack_can_follow_the_measured_arc_above_comfort_acceleration():
    from apex.control import Tracker

    for virtual in (False, True):
        tracker = Tracker(model_path=True)
        tracker.virtual_rack = virtual
        for i in range(90):
            cmd = tracker.spring_control(10.0, (-4.5, 0.0), 0.02, 36.0, None)
        assert tracker.curvature == pytest.approx(0.045 if virtual else 0.03)
        assert 0.0 < cmd.steering < 1.0
        for i in range(100):
            cmd = tracker.spring_control(5.0, (-10.0, 0.0), 0.02, 36.0, None)
        assert abs(cmd.steering) <= 1.0
        assert tracker.curvature <= np.tan(tracker.effective_lock(5.0)) / tracker.wheelbase


def test_web_pedal_can_override_a_false_lead_only_during_the_press():
    from time import perf_counter

    from apex.cockpit import TouchPad
    from apex.control import Plan
    from apex.supervision import Mode, Supervisor
    from apex.types import Prediction

    s = Supervisor(dict(wheel=dict(enabled=False), web_drive=True, realtime=True))
    s.owned, s.mode, s.last_good, s.touchpad = True, Mode.AUTO, perf_counter(), TouchPad()
    p = pose(speed=0.0)
    s.plan = Plan(
        p,
        Prediction(
            np.zeros((33, 3)),
            action=(0.0, -0.25),
            details=dict(
                speed=[0.0] * 33,
                lead_prob=[1.0],
                lead_xy=[9.0, 0.0],
                lead_xy_std=[4.0, 0.0],
                image_pair_complete=True,
            ),
        ),
    )
    assert s.tick(p, 0.02).brake
    s.pedal_request = 1.0
    for _ in range(12):
        cmd = s.tick(p, 0.02)
    assert cmd.throttle > 0.0 and not cmd.brake and not s.pedal_block
    s.pedal_request = 0.0
    assert s.tick(p, 0.02).brake and not s.tick(p, 0.02).throttle
    s.pedal_request = 1.0
    s.advice.advice.append(("wait", 0.0))
    assert not s.tick(p, 0.02).throttle


@pytest.mark.parametrize("side", [-1, 1])
def test_winding_down_depends_on_actual_rack_and_exit(side):
    turn = Junction(road(heading=-side * 0.7), road(heading=side * 0.15), side)

    def fit(yaw, j=turn, v=2.0):
        return finish_steering(
            pose(speed=v), j, False, 2.7, side * 0.12, side * 0.4, side * yaw, 0.05, 5.0
        )

    assert fit(0.4) == 0.0
    assert fit(0.01) == side * 0.12
    assert fit(0.01, v=5.0) == 0.0  # Jerk dominates the steering rate at higher speed.
    assert fit(0.4, replace(turn, outgoing=road(length=2.0))) == side * 0.12


def test_conflicting_branch_requires_visible_room():
    j = Junction(road(), road((6.0, 0.0), -0.6), -1)
    w = TurnWindow(j, False, 0.6, visual_branch=True)
    path = np.column_stack((np.arange(20.0), np.zeros(20)))
    plan = SimpleNamespace(details={})
    assert w._branch(pose(), plan, path, 10.0, 0.01, 0.99, 0.95) is None
    plan.details["edges"] = np.array([[4.0] * 33, [-4.0] * 33])
    assert w._branch(pose(), plan, path, 10.0, 0.01, 0.99, 0.95)["route_k"] < 0.0
    plan.details["edges"][1] = -0.3
    assert w._branch(pose(), plan, path, 10.0, 0.01, 0.99, 0.95) is None


def test_intervening_side_road_only_delays_matching_direction():
    graph = SimpleNamespace(
        links={1: [0, 2, 3]},
        section=lambda *_: road(),
        points=np.array([[0.0, 0.0], [8.0, 0.0], [22.0, 0.0], [10.0, 6.0]]),
    )
    n = SimpleNamespace(roads=graph, route=[1, 2, 4], previous=0, turn_node=4)
    assert Navigator._earlier_opening(n, 1)
    assert not Navigator._earlier_opening(n, -1)
    n.turn_node = 1
    assert not Navigator._earlier_opening(n, 1)


@pytest.mark.parametrize("side", [-1, 1])
def test_tangent_entry_requires_visual_support_on_one_way_road(side):
    a = road()
    b = road((8.0, 0.0), side * math.pi / 2, radius=1.6)
    j = Junction(a, b, side)
    k = side * 0.03
    assert tangent_entry(pose(), j, 2.7, k, 0.0) == k
    assert tangent_entry(pose(), j, 2.7, -k, 1.0) == -k
    assert abs(tangent_entry(pose(), j, 2.7, k, 0.8)) > abs(k)
    across = replace(j, incoming=road((-12.0, 0.0)))
    across = replace(across, incoming=replace(across.incoming, two_way=True, lanes=(1, 1)))
    assert tangent_entry(pose(), across, 2.7, k, 1.0, left_traffic=side > 0) == k
    assert tangent_entry(pose(x=-20.0), j, 2.7, k, 1.0) == k


def test_earlier_visual_turn_only_inside_crossing_approach():
    a = replace(road((-12.0, 0.0), length=12.0), two_way=True, lanes=(1, 1))
    b = road((0.0, 0.0), math.pi / 2, radius=2.0)
    j = Junction(a, b, 1)
    _, opening = j.tangent_arc()
    p = pose(-opening - 1.0)
    assert tangent_entry(p, j, 2.7, 0.01, 0.9, path_k=0.07) > 0.01
    assert tangent_entry(p, j, 2.7, 0.01, 0.9, path_k=-0.07) == 0.01
    assert tangent_entry(pose(-opening - 4.0), j, 2.7, 0.01, 0.9, path_k=0.07) == 0.01


def test_exit_uses_only_a_connected_narrower_continuation():
    b = road(heading=0.4, length=7.0)
    j = Junction(road(heading=-0.8), b, 1)
    continuation = road(b.start + b.length * b.direction, heading=-0.4, radius=1.5)

    def fit(edge):
        return finish_steering(
            pose(speed=2.0), j, False, 2.7, 0.12, 0.3, 0.36, 0.04, 5.0, [b, edge]
        )

    assert fit(continuation) == 0.0
    assert fit(replace(continuation, start=np.array([9.0, 0.0]))) == 0.12
    assert fit(replace(continuation, radius=3.0)) == 0.12


def test_no_straightening_through_a_continuing_bend():
    b = replace(road(heading=0.18, length=9.0), two_way=True, lanes=(1, 1))
    j = Junction(road(heading=-0.7), b, 1)
    following = replace(b, start=b.start + b.direction * b.length, direction=np.array([0.8, 0.6]))

    def fit(edge):
        return finish_steering(pose(), j, False, 2.7, 0.1, 0.25, 0.5, 0.05, 5.0, [b, edge])

    assert fit(following) == 0.1
    assert fit(replace(following, direction=b.direction)) == 0.0


@pytest.mark.parametrize(
    "cold,web,keep", [(True, True, True), (False, True, False), (True, False, False)]
)
def test_stale_pair_never_supplies_gas(cold, web, keep):
    from time import perf_counter

    from apex.control import Plan
    from apex.supervision import Mode, Supervisor
    from apex.types import Prediction

    s = Supervisor(
        dict(
            wheel=dict(enabled=False),
            web_drive=web,
            realtime=True,
            engage_from_plan=True,
            max_age=0.2,
        )
    )
    s.owned, s.mode, s.departing, s.last_good = True, Mode.AUTO, True, perf_counter()
    s.plan = Plan(
        pose(speed=0.0),
        Prediction(
            np.zeros((33, 3)),
            action=(0.0, 1.0),
            details=dict(speed=[0.0] * 33, image_pair_complete=not cold),
        ),
    )
    cmd = s.tick(pose(t=0.21, speed=0.0), 0.01)
    assert cmd.brake and not cmd.throttle and s.plan is None
    assert s.departing == keep
