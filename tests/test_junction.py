"""Static lane geometry is a residual on a visual turn, never a turn command."""

from dataclasses import replace

import numpy as np
import pytest

from apex.control import Plan, Tracker, corner_preview, junction_feedback
from apex.navigation import Junction, Navigator, RoadMap, Section
from apex.types import Pose, Prediction
from scripts.replay_steering import recorded_map


def crossing(side=1, shift=0.0, distance=18.0, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p = Pose(0.0, np.array([shift, 0.0, 0.0]), rot, 6.0)
    # Two-way approach, diagonal connector, two outgoing one-way lanes.
    pts = p.world(
        np.array(
            [
                [-45.0, 2.0 * side, 0.0],
                [distance - 5.0, 2.0 * side, 0.0],
                [distance, 7.0 * side, 0.0],
                [distance, 45.0 * side, 0.0],
                [distance, 75.0 * side, 0.0],
            ]
        )
    )
    roads = RoadMap(
        {
            "a": [pts[0], 4.0, ["b"], [[1, 1]]],
            "b": [pts[1], 4.0, ["a", "c"], [[1, 1], [1, 0]]],
            "c": [pts[2], 4.0, ["d"], [[2, 0]]],
            "d": [pts[3], 4.0, ["e"], [[2, 0]]],
            "e": [pts[4], 4.0, [], []],
        }
    )
    nav = Navigator(roads)
    nav.go(p, 4)
    nav.desire(p)
    angle = np.linspace(0.0, np.pi / 2, 33)
    path = (distance - 2.0) * np.column_stack(
        (np.sin(angle), side * (1.0 - np.cos(angle)), 0.0 * angle)
    )
    return nav, p, p.world(path)


@pytest.mark.parametrize("side", [-1, 1])
def test_curve_envelope_depends_on_available_width_and_visible_bend(side):
    a = Section(np.array([-80.0, 0.0]), np.array([1.0, 0.0]), 80.0, 6.0, True, (1, 1))
    b = Section(np.zeros(2), np.array([0.0, side]), 50.0, 6.0, True, (1, 1))
    j = Junction(a, b, side)
    pose = Pose(0.0, np.array([-18.0, 3.0 * side, 0.0]), np.eye(3), 11.0)
    angle = np.linspace(0.0, np.pi / 2, 33)
    world = pose.world(15.0 * np.c_[np.sin(angle), side * (1.0 - np.cos(angle)), 0.0 * angle])

    def fit(ego=pose, path=world, turn=j, rate=0.52):
        return corner_preview(ego, path, turn, side > 0, 2.81, 0.59, rate, 3.0, 5.0)

    far = replace(pose, pos=np.array([-40.0, 3.0 * side, 0.0]))
    near = replace(pose, pos=np.array([-9.0, 3.0 * side, 0.0]))
    inside = fit(near)
    assert inside["corner_radius"] == pytest.approx((3.0 - 0.95) / (1.0 - np.sqrt(0.5)))
    assert inside["corner_speed"] == pytest.approx(np.sqrt(3.0 * inside["corner_radius"]))
    assert fit(far)["corner_speed"] > fit()["corner_speed"] >= inside["corner_speed"]
    assert fit(far, rate=0.35)["corner_speed"] < fit(far, rate=0.7)["corner_speed"]
    wider = Junction(replace(a, radius=8.0), replace(b, radius=8.0), side)
    assert fit(near, turn=wider)["corner_speed"] > inside["corner_speed"]
    assert fit(path=pose.world(np.c_[np.arange(33.0), np.zeros((33, 2))])) is None
    assert fit(path=world * np.array([1.0, -1.0, 1.0])) is None
    assert fit(path=world + np.array([70.0, 0.0, 0.0])) is None
    assert fit(turn=Junction(a, replace(b, lanes=(0, 0)), side)) is None
    assert fit(replace(pose, pos=np.array([5.0, 0.0, 0.0]))) is None


def test_grouped_exit_lanes_and_lifetime():
    nav, p, world = crossing()
    j = nav.junction()
    assert j.incoming.lanes == (1, 1)
    assert np.allclose(j.outgoing.direction, [0.0, 1.0])
    assert j.outgoing.lane_offset(1) == 2.0
    assert j.outgoing.lane_offset(-1) == -2.0
    assert j.incoming.lane_offset(1) == -2.0
    assert j.incoming.lane_offset(-1, True) == 2.0
    toward = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    nav.update(replace(p, pos=world[-1], rotation=toward))
    assert nav.junction() is j
    nav.update(replace(p, pos=np.array([16.0, 60.0, 0.0]), rotation=toward))
    assert nav.junction() is None
    nav.go(p, 1)
    assert nav.junction() is None


def test_replay_lanes_roundtrip_and_legacy(tmp_path):
    nav, _, _ = crossing()
    m = nav.roads
    for legacy in (False, True):
        extra = {} if legacy else dict(lane_counts=m.lane_counts)
        np.savez(tmp_path / "roads.npz", points=m.points, widths=m.widths, edges=m.edges, **extra)
        restored = recorded_map(tmp_path)
        assert np.array_equal(restored.edges, m.edges)
        assert np.array_equal(
            restored.lane_counts, np.zeros_like(m.lane_counts) if legacy else m.lane_counts
        )
        assert restored.section(2, 3).lane_offset(1) == (None if legacy else 2.0)


def test_lane_advice_is_separate_from_request():
    m = RoadMap(
        {
            "a": [[-70.0, 0.0, 0.0], 8.0, ["b"], [[2, 2]]],
            "b": [[0.0, 0.0, 0.0], 8.0, ["c"], [[1, 1]]],
            "c": [[0.0, -50.0, 0.0], 4.0, [], []],
        }
    )
    nav = Navigator(m)
    p = Pose(0.0, np.array([-45.0, -2.0, 0.0]), np.eye(3), 7.0)
    nav.go(p, 2)
    assert nav.approach_lane(p) == dict(side="right", in_lane=False)
    assert nav.approach_lane(replace(p, pos=np.array([-35.0, -6.0, 0.0])))["in_lane"]
    assert nav.desire(p) == 0 and nav.junction() is None
    nav.route = []
    assert nav.approach_lane(p) is None


@pytest.mark.parametrize("side,traffic", [(1, False), (-1, True)])
def test_approach_penalty_is_mirrored_and_pose_invariant(side, traffic):
    def fit(angle, shift):
        nav, p, w = crossing(side, shift, angle=angle)
        return junction_feedback(
            p, w, nav.junction(), 2.81, 0.06 * side, 0.06 * side, traffic, unwind_time=0.6
        )

    result = fit(0.75, 137.0)
    assert result["lane_k"] == pytest.approx(fit(0.0, 0.0)["lane_k"])
    assert 0.0 <= result["lane_k"] * side < 0.06
    assert result["lane_offset"] == 2.0 * side


def test_feedback_requires_matching_visual_forecast_and_finite_branch():
    nav, p, world = crossing()
    j = nav.junction()
    straight = np.column_stack((np.arange(33.0), np.zeros((33, 2))))
    for forecast in (straight, world * [1.0, -1.0, 1.0], world * 0.1, world * 0.0):
        assert junction_feedback(p, forecast, j, 2.81, 0.03, 0.04, unwind_time=0.6) is None
    assert junction_feedback(p, world, j, 2.81, 0.04, -0.03, unwind_time=0.6) is None
    assert junction_feedback(p, world, j, 2.81, 0.04, 0.0, unwind_time=0.6) is None
    nav.conflict = "recalcul"
    assert nav.junction() is None


def test_approach_cannot_reverse_steering_to_erase_an_existing_offset():
    nav, p, w = crossing(distance=14.0)
    shift = np.array([0.0, 3.5, 0.0])
    feedback = junction_feedback(
        replace(p, pos=p.pos + shift), w + shift, nav.junction(), 2.81, 0.06, 0.06, unwind_time=0.6
    )
    assert 0.0 < feedback["lane_k"] < 0.06


def test_different_steering_same_longitudinal_control():
    nav, p, w = crossing()
    plan = Plan(p, Prediction(p.local(w), action=(-1.5, 0.9), details={"speed": np.full(33, 6.0)}))

    def run(j):
        tracker = Tracker(path_feedback=True)
        for _ in range(12):
            cmd = tracker.update(p, plan, 0.05, 0.2, sections=nav.sections(), junction=j)
        return cmd, tracker

    old, t0 = run(None)
    new, t1 = run(nav.junction())
    assert old.steering > new.steering
    assert replace(new, steering=old.steering) == old
    assert t0.curve_speed == t1.curve_speed
    assert "lane_k" in t1.visual_mix and "lane_k" not in t0.visual_mix


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("theta", [0.35, 0.58, 0.85])
def test_exit_does_not_unwind_a_tangent_circle_prematurely(side, theta):
    # Both arms have a single centred lane. An exact constant-radius
    # prediction reaches the exit tangentially and needs no correction.
    a = Section(np.array([-80.0, 0.0]), np.array([1.0, 0.0]), 80.0, 4.0, True, (1, 0))
    b = Section(np.zeros(2), np.array([0.0, float(side)]), 70.0, 4.0, True, (1, 0))
    j = Junction(a, b, side)
    r = 15.0
    f = np.array([np.sin(theta), side * np.cos(theta), 0.0])
    rot = np.column_stack((f, [-f[1], f[0], 0.0], [0.0, 0.0, 1.0]))
    angles = np.linspace(theta, 0.0, 33)
    path = r * np.column_stack((np.cos(angles) - 1.0, side * (1.0 - np.sin(angles)), 0.0 * angles))
    p = Pose(0.0, path[0], rot, 2.0)
    # Mirror the traffic convention with the entire crossing so an inside
    # kerb penalty on the approach cannot affect this exit-only invariant.
    result = junction_feedback(
        p,
        path,
        j,
        2.81,
        side / r,
        side / r,
        left_traffic=side < 0,
        unwind_time=0.6,
        tangent_exit=True,
    )
    assert result and result["support"] > 0.8
    assert result["lane_k"] == pytest.approx(side / r)


@pytest.mark.parametrize("d", [-0.01, 0.0, 0.01])
def test_almost_parallel_to_the_exit_has_no_singular_tangent(d):
    enter = Section(np.array([-30.0, 0.0]), np.array([1.0, 0.0]), 30.0, 5.0, True, (1, 0))
    leave = Section(np.zeros(2), np.array([0.0, 1.0]), 90.0, 5.0, True, (1, 0))
    pose = Pose(
        0.0,
        np.array([-d, 8.0, 0.0]),
        np.array(
            [
                [0.15, -np.sqrt(1.0 - 0.15**2), 0.0],
                [np.sqrt(1.0 - 0.15**2), 0.15, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        1.4,
    )
    path = np.column_stack((np.zeros(33), 8.0 + np.arange(33.0), np.zeros(33)))
    result = junction_feedback(
        pose, path, Junction(enter, leave, 1), 2.81, 0.06, 0.06, unwind_time=0.6, tangent_exit=True
    )
    assert result and np.isfinite(result["lane_k"]) and abs(result["lane_k"]) < 0.2


@pytest.mark.parametrize("side", [-1, 1])
def test_slow_turn_request_is_based_on_time_and_road_width(side):
    nav, p, path = crossing(side=side, distance=22.0)
    nav.last_pulse = None
    assert nav.turn_node in nav.junctions
    nav.turn_distance = 18.0
    assert nav.desire(replace(p, speed=2.0), wheelbase=2.8) == 0
    assert nav.junction() is None
    expected = 1 if side > 0 else 2
    assert nav.desire(replace(p, speed=5.0), wheelbase=2.8) == expected
    # Slowing while approaching does not undo a pulse already emitted.
    assert nav.desire(replace(p, speed=0.0), wheelbase=2.8) == expected
    nav.last_pulse = None
    nav.turn_distance = 9.0
    assert nav.desire(replace(p, speed=0.0), wheelbase=2.8) == expected
    nav.conflict = "route"
    assert nav.desire(p, wheelbase=2.8) == 0


@pytest.mark.parametrize("traffic,near", [(False, -1), (True, 1)])
def test_turn_preview_uses_front_axle_and_offset_of_receiving_lane(traffic, near):
    # From a stationary car, the near lane is within turning range.
    # The far lane at the same centreline distance is still ahead.
    edge = Section(np.array([-35.0, 0.0]), np.array([1.0, 0.0]), 35.0, 4.0, True, (1, 1))
    p = Pose(0.0, np.array([-13.0, -2.0, 0.0]), np.eye(3), 0.0)
    for side in (-1, 1):
        nav = Navigator()
        other = Section(np.zeros(2), np.array([0.0, float(side)]), 30.0, 4.0, True, (1, 1))
        nav.junctions[1] = Junction(edge, other, side)
        nav.turn_node = 1
        nav.route = [1, 2]
        nav.next_turn = "left" if side == 1 else "right"
        nav.turn_distance = 13.0
        assert bool(nav.desire(p, wheelbase=2.8, lane_preview=True, left_traffic=traffic)) == (
            side == near
        )


@pytest.mark.parametrize("side,traffic", [(1, False), (-1, True)])
def test_turn_request_reaches_the_start_of_the_geometric_arc(side, traffic):
    edge = Section(np.array([-35.0, 0.0]), np.array([1.0, 0.0]), 35.0, 4.0, True, (1, 1))
    other = Section(np.zeros(2), np.array([0.0, float(side)]), 30.0, 4.0, True, (1, 1))
    j = Junction(edge, other, side)
    radius, distance = j.tangent_arc(traffic, 0.95)
    assert radius == pytest.approx((2.0 + np.sqrt(2.0)) * (4.0 + 2.0 - 0.95))
    assert distance == pytest.approx(radius - 2.0)
    assert (
        Junction(edge, replace(other, start=np.array([35.0, 0.0])), side).tangent_arc(traffic)
        is None
    )
    assert Junction(edge, other, -side).tangent_arc(traffic) is None
    assert Junction(edge, replace(other, lanes=(0, 0)), side).tangent_arc(traffic) is None
    p = Pose(0.0, np.array([-distance, -2.0 * side, 0.0]), np.eye(3), 1.2)
    nav = Navigator()
    nav.junctions[1] = j
    nav.turn_node = 1
    nav.route = [1, 2]
    nav.next_turn = "left" if side == 1 else "right"
    nav.turn_distance = distance + 0.1
    opts = dict(wheelbase=2.8, lane_preview=True, left_traffic=traffic, arc_preview=True)
    assert nav.desire(p, **opts) == 0
    nav.turn_distance = distance - 0.1
    assert nav.desire(p, **opts) == (1 if side == 1 else 2)


@pytest.mark.parametrize("side", [-1, 1])
def test_reachable_speed_uses_distance_visual_extent_and_existing_steering(side):
    from apex.control import turn_reach

    entry = Section(np.array([-80.0, 0.0]), np.array([1.0, 0.0]), 80.0, 6.0, True, (1, 1))
    leave = Section(np.zeros(2), np.array([0.0, side]), 50.0, 6.0, True, (1, 1))
    j = Junction(entry, leave, side)

    def evaluate(x=-20.0, steering=0.0, length=40.0, y=3.0, v=10.0, junction=j):
        p = Pose(0.0, np.array([x, y * side, 0.0]), np.eye(3), v)
        path = p.world(np.c_[np.linspace(0.0, length, 33), np.zeros((33, 2))])
        return turn_reach(p, path, junction, side > 0, 2.81, 0.59, 0.52, 3.0, 5.0, steering)

    base = evaluate()
    late = evaluate(x=-10.0)
    assert late["corner_speed"] < base["corner_speed"] < evaluate(-40.0)["corner_speed"]
    assert evaluate(steering=0.3 * side)["corner_speed"] > base["corner_speed"]
    assert evaluate(steering=-0.3 * side)["corner_speed"] < base["corner_speed"]
    assert evaluate(length=7.0) is None
    assert evaluate(length=-40.0) is None
    assert evaluate(y=18.0) is None
    assert evaluate(v=0.0) is None
    assert (
        evaluate(junction=replace(j, outgoing=replace(leave, start=np.array([25.0, 0.0])))) is None
    )
    assert evaluate(junction=replace(j, outgoing=replace(leave, lanes=(0, 0)))) is None
    assert evaluate(junction=replace(j, side=-side)) is None


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("wheelbase,lock", [(2.813, 34.0), (3.2, 25.0)])
def test_slow_turn_uses_vehicle_lock_but_preserves_speed_and_jerk_limits(side, wheelbase, lock):
    t = Tracker(wheelbase=wheelbase, lock_deg=lock, steering_rate=0.5)
    for _ in range(250):
        before = t.steering
        t.spring_control(2.0, (-side * 4.0, 0.0), 0.01, 12.0, None)
        assert abs(t.steering - before) <= 0.0050001
    assert t.curvature == pytest.approx(side * np.tan(np.radians(lock)) / wheelbase)
    assert t.steering == pytest.approx(side)
    t.reset()
    for _ in range(150):
        last = t.curvature
        t.spring_control(10.0, (-side * 6.0, 0.0), 0.01, 12.0, None)
        assert abs(t.curvature - last) * 100.0 <= t.lateral_jerk * 0.01 + 1.0e-9
    assert t.curvature * 100.0 == pytest.approx(side * t.lateral_accel)


@pytest.mark.parametrize("side", [-1, 1])
def test_moving_desire_times_front_axle_to_cross_street(side):
    nav, p, _ = crossing(side=side, distance=30.0)
    nav.last_pulse = None
    j = nav.junctions[nav.turn_node]
    moving = replace(p, speed=5.0)
    at = moving.speed * 4.0 + j.outgoing.radius + 2.8
    nav.turn_distance = at + 0.1
    assert not nav.desire(moving, wheelbase=2.8, entry_preview=True)
    nav.turn_distance = at - 0.1
    assert not nav.desire(moving, wheelbase=2.8)
    assert nav.desire(moving, wheelbase=2.8, entry_preview=True) == (1 if side > 0 else 2)
    assert nav.desire(replace(moving, speed=0.0), wheelbase=2.8, entry_preview=True)
    nav.conflict = "route"
    assert not nav.desire(moving, wheelbase=2.8, entry_preview=True)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("degrees", [90.0, 75.0, 56.0, 46.0])
def test_constant_radius_does_not_accumulate_a_second_steering_delay(side, degrees):
    from apex.control import turn_reach

    entry = Section(np.array([-80.0, 0.0]), np.array([1.0, 0.0]), 80.0, 6.0, True, (1, 1))
    leave = Section(np.zeros(2), np.array([0.0, side]), 50.0, 6.0, True, (1, 1))
    j = Junction(entry, leave, side)
    remaining = np.radians(degrees)
    yaw = side * (np.pi / 2.0 - remaining)
    c, s = np.cos(yaw), np.sin(yaw)
    radius = 13.0
    x = -3.0 - radius * (1.0 - np.cos(remaining))
    y = side * (3.0 + radius * (1.0 - np.sin(remaining)))
    p = Pose(
        0.0, np.array([x, y, 0.0]), np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), 6.0
    )
    world = np.array([p.pos, [-3.0, 5.0 * side, 0.0], [-3.0, 15.0 * side, 0.0]])
    steer = side * np.arctan(2.81 / radius) / 0.59

    def limit(amount, mode=True):
        return turn_reach(
            p, world, j, side > 0, 2.81, 0.59, 0.52, 3.0, 5.0, amount * steer, progress=mode
        )["corner_speed"]

    assert limit(0.0) == limit(0.0, False)
    assert limit(-1.0) == limit(-1.0, False)
    assert limit(0.0) < limit(0.5) < limit(1.0)
    assert limit(1.0) == pytest.approx(np.sqrt(3.0 * radius))
    assert limit(1.1) == pytest.approx(limit(1.0))
    assert limit(1.0, False) < limit(1.0)


def test_corner_reach_mode_is_explicit():
    assert Tracker(corner_reach="progress").corner_reach == "progress"
    with pytest.raises(ValueError):
        Tracker(corner_reach="true")


@pytest.mark.parametrize("side,traffic", [(1, False), (-1, True)])
def test_tangent_request_reaches_a_stopped_approach_without_extending_over_a_fork(side, traffic):
    def approach(length):
        a = Section(np.array([-length, 0.0]), np.array([1.0, 0.0]), length, 3.5, True, (1, 1))
        b = Section(np.zeros(2), np.array([0.0, side]), 50.0, 2.85, False, (1, 0))
        nav = Navigator()
        nav.junctions[1] = j = Junction(a, b, side)
        nav.turn_node = 1
        nav.route = [1, 2]
        nav.next_turn = "left" if side == 1 else "right"
        return nav, j.tangent_arc(traffic)[1]

    nav, dist = approach(28.0)
    p = Pose(0.0, np.array([-dist - 5.0, -side * 1.75, 0.0]), np.eye(3), 0.0)
    opts = dict(wheelbase=2.8, lane_preview=True, left_traffic=traffic, arc_preview=True)
    nav.turn_distance = dist + 5.7
    assert not nav.desire(p, **opts, entry_preview="tangent")
    nav.turn_distance = dist + 5.0
    assert not nav.desire(p, **opts, entry_preview=True)
    assert nav.desire(p, **opts, entry_preview="tangent") == (1 if side == 1 else 2)
    assert nav.last_pulse[0] == 1
    short, _ = approach(dist + 4.0)
    short.turn_distance = dist + 5.0
    assert not short.desire(p, **opts, entry_preview="tangent")
    short.turn_distance = dist + 3.8
    short.conflict = "route"
    assert not short.desire(p, **opts, entry_preview="tangent")


@pytest.mark.parametrize("side,traffic", [(1, False), (-1, True), (-1, False), (1, True)])
@pytest.mark.parametrize("angle", [0.0, 0.76])
def test_swept_inside_corner_preserves_a_valid_arc_and_the_visual_sign(side, traffic, angle):
    from apex.control import corner_residual

    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    u, v = rot[:2, 0], rot[:2, 1]
    origin = np.array([7.0, -4.0])
    a = Section(origin - 30.0 * u, u, 30.0, 4.0, True, (1, 1))
    b = Section(origin, side * v, 35.0, 4.0, True, (1, 1))
    j = Junction(a, b, side)
    xy = origin - 11.0 * u + (2.0 if traffic else -2.0) * v
    p = Pose(0.0, np.r_[xy, 0.0], rot, 5.0)

    def fit(k, vehicle=p, support=1.0, junction=j):
        return corner_residual(vehicle, junction, traffic, 2.8, 1.0, k, support)

    # The critical inside vertex is 7 m ahead and 2 m to the turning side.
    # A radius of 26 m just touches the swept edge.
    assert fit(side / 26.0) == pytest.approx(side / 26.0)
    assert fit(0.0) == 0.0
    assert fit(-side * 0.1) == -side * 0.1
    assert 0.0 < side * fit(side * 0.1) < side * fit(side * 0.1, support=0.5) < 0.1
    assert fit(side * 0.1, support=0.0) == side * 0.1
    assert fit(side * 0.1, replace(p, pos=p.pos + rot[:, 0] * 8.0)) == side * 0.1
    split = replace(j, outgoing=replace(b, start=origin + u))
    assert fit(side * 0.1, junction=split) == side * 0.1


@pytest.mark.parametrize("size,usable", [(3.8, False), (5.5, True)])
def test_corner_feedback_needs_a_drivable_arc_and_a_visual_turn(size, usable):
    a = Section(np.array([-80.0, 0.0]), np.array([1.0, 0.0]), 80.0, size, True, (1, 1))
    b = Section(np.zeros(2), np.array([0.0, -1.0]), 90.0, size, True, (1, 1))
    j = Junction(a, b, -1)
    p = Pose(0.0, np.array([-15.0, -size / 2, 0.0]), np.eye(3), 4.0)
    x = np.linspace(0, np.pi / 2, 33)
    path = p.pos + (15.0 - size / 2.0) * np.column_stack((np.sin(x), np.cos(x) - 1.0, 0 * x))
    kw = dict(unwind_time=0.6, min_radius=2.81 / np.tan(np.radians(34.0)))
    before = junction_feedback(p, path, j, 2.81, -0.15, -0.15, **kw)
    after = junction_feedback(p, path, j, 2.81, -0.15, -0.15, corner_clearance=True, **kw)
    assert ("corner_delta_k" in after) == usable
    if usable:
        assert before["lane_k"] < after["lane_k"] < 0.0
    else:
        assert before == after
    assert junction_feedback(p, path, j, 2.81, 0.0, 0.0, corner_clearance=True, **kw) is None
    assert (
        junction_feedback(p, path[:2], j, 2.81, -0.15, -0.15, corner_clearance=True, **kw) is None
    )


@pytest.mark.parametrize(
    "through,earlier,allowed", [(False, False, True), (True, False, False), (False, True, False)]
)
def test_end_of_road_preview_never_skips_an_intervening_choice(through, earlier, allowed):
    m = RoadMap(
        {
            "0": [[-100.0, 0.0, 0.0], 5.0, ["1"], [[1, 1]]],
            "1": [
                [-32.0, 0.0, 0.0],
                5.0,
                ["0", "2"] + (["6"] if earlier else []),
                [[1, 1]] * (2 + earlier),
            ],
            "2": [
                [0.0, 0.0, 0.0],
                5.0,
                ["1", "3", "4"] + (["5"] if through else []),
                [[1, 1]] * (3 + through),
            ],
            "3": [[0.0, 50.0, 0.0], 5.0, ["2"], [[1, 1]]],
            "4": [[0.0, -50.0, 0.0], 5.0, ["2"], [[1, 1]]],
            "5": [[60.0, 0.0, 0.0], 5.0, [], []],
            "6": [[-32.0, 50.0, 0.0], 5.0, [], []],
        }
    )
    p = Pose(0.0, np.array([-38.0, -2.5, 0.0]), np.eye(3), 0.0)
    n = Navigator(m)
    n.go(p, 3)
    opts = dict(wheelbase=2.8, lane_preview=True, arc_preview=True)
    assert n.desire(p, **opts, entry_preview="tangent") == 0
    assert n.desire(p, **opts, entry_preview="terminal") == int(allowed)
    n.last_pulse = None
    n.turn_distance = 60.0
    assert n.desire(p, **opts, entry_preview="terminal") == 0


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["split", "no_merge", "two_way", "opposed", "fork", "minor"])
def test_split_entry_comes_before_the_opposite_turn_on_the_ring(side, case):
    # The route bends in three small steps before merging into a one-way
    # carriageway. Only the next fork after the merge bends the other way.
    angle = np.array([0.0, 12.0, 25.0, 42.0, 42.0, -20.0, -20.0]) * side
    if case == "minor":
        angle[1:4] = [3 * side, 8 * side, 11 * side]
    if case == "opposed":
        angle[2] = 6 * side
    ang = np.deg2rad(angle)
    pts = np.vstack(
        ([0.0, 0.0, 0.0], np.cumsum(np.c_[np.cos(ang), np.sin(ang), 0.0 * ang] * 12.0, axis=0))
    )
    nodes = {str(i): [p, 3.0, [str(i + 1)], [[1, 0]]] for i, p in enumerate(pts)}
    nodes["7"][2:] = [[], []]
    nodes["0"][3] = [[1, 1]]
    nodes["1"][2:] = [["0", "2"], [[1, 1], [1, 0]]]
    if case != "no_merge":
        nodes["8"] = [pts[4] + [4.0, -12.0 * side, 0.0], 3.0, ["4"], [[1, 0]]]
    if case == "two_way":
        nodes["2"][2:] = [["1", "3"], [[1, 1], [1, 0]]]
    if case == "fork":
        nodes["2"][2:] = [["3", "9"], [[1, 0], [1, 0]]]
        nodes["9"] = [pts[2] + [1.0, 10.0, 0.0], 3.0, [], []]
    nav = Navigator(RoadMap(nodes))
    route = list(range(1, 8))
    groups = list(nav._divided_entries(0, route))
    if case != "split":
        assert not groups
        return
    assert len(groups) == 1 and groups[0][:2] == (0, 2)
    assert groups[0][2] == pytest.approx(side * 42.0)
    pose = Pose(0.0, np.array([3.0, 0.0, 0.0]), np.eye(3), 11.0)
    nav.go(pose, 7)
    assert nav.turn_node == 3 and nav.desire(pose, wheelbase=2.7) == (1 if side > 0 else 2)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["compact", "long", "reverse", "choice", "parallel"])
def test_split_exit_compares_second_tangent_at_a_short_fork(side, case):
    def vec(degrees, d):
        a = np.deg2rad(side * degrees)
        return d * np.array([np.cos(a), np.sin(a), 0.0])

    c = vec(28.0, 24.0 if case == "long" else 9.0)
    after = 22.0 if case == "reverse" else 36.0 if case == "parallel" else 42.0
    exits = ["d", "x"] if case == "choice" else ["d"]
    roads = RoadMap(
        {
            "a": [[-25.0, 0.0, 0.0], 2.5, ["b"], [[1, 0]]],
            "b": [[0.0, 0.0, 0.0], 2.5, ["c", "e"], [[1, 0], [1, 0]]],
            "c": [c, 2.5, exits, [[1, 0]] * len(exits)],
            "d": [c + vec(after, 6.0), 2.5, [], []],
            "e": [vec(-6.0, 15.0), 2.5, [], []],
            "x": [c + [10.0, 0.0, 0.0], 2.5, [], []],
        }
    )
    nav = Navigator(roads)
    route = [1, 2, 3]
    nav._forks = nav._find_forks(0, route)
    exits = list(nav._split_turns(route))
    if case == "compact":
        assert len(exits) == 1 and exits[0] == pytest.approx((0, 1, 42.0 * side))
    else:
        assert not exits
