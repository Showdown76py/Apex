from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from apex.guidance import Bend, Channel, Corridor, RouteIntent, TurnExit, lane_evidence
from apex.navigation import Approach, Fork, Section
from apex.spring import DESIRES


def data(side=1):
    e = Section(np.zeros(2), np.array([1.0, 0.0]), 35.0, 3.7, False, (2, 0))
    left = replace(e, start=np.array([35.0, 0.0]), direction=np.array([0.96, 0.28 * side]))
    right = replace(left, direction=np.array([0.96, -0.28 * side]))
    ap = Approach(e, left, side, 50.0)
    fork = Fork(e, left, right, side, 35.0)
    p = SimpleNamespace(speed=10.0)
    nav = SimpleNamespace(
        route_version=2,
        route=[1, 2],
        conflict="",
        turn_node=3,
        approach=lambda p: ap,
        fork=lambda p: fork,
        desire=lambda p: 0,
        approach_lane=lambda p, left_traffic: {"in_lane": False},
    )
    lines = np.tile(np.array([5.4, 1.8, -1.8, -5.4])[:, None], (1, 33))
    plan = SimpleNamespace(details={"lanes": lines, "probs": [0.95] * 4})
    return p, nav, plan


@pytest.mark.parametrize("side", [-1, 1])
def test_one_request_for_visible_adjacent_map_lane(side):
    req = RouteIntent({"routing_desires": True, "beam": {"traffic": 0}})
    p, n, y = data(side)
    code, key = req.request(n, p, y)
    assert DESIRES[code] == ("laneChangeLeft" if side == 1 else "laneChangeRight")
    assert key and req.request(n, p, y) == (0, None)
    n.approach = lambda _: None
    assert req.request(n, p, y) == (0, None)
    n.desire = lambda _: 1
    assert req.request(n, p, y) == (1, (2, 3, 1))


@pytest.mark.parametrize("side", [-1, 1])
def test_keep_side_at_shallow_split_once(side):
    p, n, y = data(side)
    n.approach = lambda _: None
    req = RouteIntent({"routing_desires": True, "beam": {"traffic": 0}})
    code, key = req.request(n, p, y)
    assert DESIRES[code] == ("keepLeft" if side == 1 else "keepRight")
    assert key and req.request(n, p, y) == (0, None)


def test_no_automatic_lane_change_from_road_count_alone():
    p, n, y = data()
    for traffic in (None, 1):
        req = RouteIntent({"routing_desires": True, "beam": {"traffic": traffic}})
        assert req.request(n, p, y) == (0, None)
    n.fork = lambda _: None
    req = RouteIntent({"routing_desires": True, "beam": {"traffic": 0}})
    assert req.request(n, p, None) == (0, None)
    y.details["probs"][0] = 0.04
    assert req.request(n, p, y) == (0, None)
    y.details["probs"][0] = 0.92
    n.approach_lane = lambda *_: {"in_lane": True}
    assert req.request(n, p, y) == (0, None)
    n.approach_lane = lambda *_: {"in_lane": False}
    p.speed = 20.0  # insufficient time for a lane change
    assert req.request(n, p, y) == (0, None)
    assert not lane_evidence({}, 1)
    assert not lane_evidence({"probs": [1.0] * 4, "lanes": [[1.0] * 33] * 4}, 1)


def straight_strip(lanes=(1, 1), left_traffic=False):
    p, n, y = data()
    p.pos = np.zeros(3)
    p.rotation = np.eye(3)
    local = np.c_[np.arange(33.0), np.zeros((33, 2))]
    e = replace(n.approach(p).incoming, radius=4.0, two_way=bool(lanes[1]), lanes=lanes)
    y.details["edges"] = np.tile(np.array([[6.0], [-6.0]]), (1, 33))
    c = Corridor([e], 10.0, None, False, left_traffic)
    return p, n, y, local, c


@pytest.mark.parametrize("left,sign", [(True, 1), (False, -1)])
def test_only_correct_crossing_prediction_to_same_direction_lanes(left, sign):
    p, _, y, path, c = straight_strip(left_traffic=left)
    p.pos[1] = sign * 2.0
    assert c.adjust(p, y, 0, path, 2.7, 0.01) is None
    path[:, 1] = np.linspace(0.0, -sign * 6.0, len(path))
    out = c.adjust(p, y, 0, path, 2.7, 0.01)
    assert sign * out["route_shift"] > 0 and sign * (out["route_k"] - 0.01) > 0
    assert not out["lane_change"]
    path[:, 1] *= -1.0
    assert sign * c.adjust(p, y, 0, path, 2.7, 0.01)["route_shift"] < 0


@pytest.mark.parametrize("side", [1, -1])
def test_change_preserves_visual_edges_and_needs_a_path(side):
    p, n, y, path, c = straight_strip(lanes=(2, 0))
    c.decision = replace(n.approach(p), side=side)
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None
    c.change = True
    y.details["edges"][0 if side > 0 else 1] = side * 1.25
    out = c.adjust(p, y, 0, path, 2.7, 0.0)
    assert out["route_shift"] == pytest.approx(0.30 * side) and out["lane_change"]
    assert c.adjust(p, y, 0, path[:9], 2.7, 0.0) is None
    assert c.adjust(p, y, 0, path[::-1], 2.7, 0.0) is None
    y.details["edges"][0, 0] = np.nan
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None
    del y.details["edges"]
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None


@pytest.mark.parametrize("side", [1, -1])
def test_exit_fit_uses_only_visible_residual_for_forecast_arrival(side):
    p, _, y, path, c = straight_strip(lanes=(2, 0))
    e = replace(c.edges[0], start=np.array([9.0, 0.0]))
    exit_lane = TurnExit({1}, e, side).at(p, 1, 10.0, False)
    out = exit_lane.adjust(p, y, 0, path, 2.7, 0.01)
    assert out["route_shift"] == pytest.approx((2.0 - 1.05**2 / 2.0) * side)
    assert out["exit_error"] == 2.0 * side
    p.pos[1] = 1.7 * side
    assert exit_lane.adjust(p, y, 0, path, 2.7, 0.01) is None
    p.pos[1] = 0.0
    y.details["edges"][0 if side > 0 else 1] = side * 1.1
    assert exit_lane.adjust(p, y, 0, path, 2.7, 0.01)["route_shift"] == pytest.approx(0.15 * side)
    assert exit_lane.adjust(p, y, 0, path[:9], 2.7, 0.01) is None
    del y.details["edges"]
    assert exit_lane.adjust(p, y, 0, path, 2.7, 0.01) is None


def test_no_attraction_to_crossing_or_distant_parallel_road():
    p, _, y, path, c = straight_strip()
    p.pos[1] = 10.0
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None
    p.pos[:2] = [0.0, 0.0]
    p.rotation[:2, :2] = [[0.0, 1.0], [-1.0, 0.0]]
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None


def test_shallow_split_can_correct_right_drift_within_one_lane():
    p, n, y, path, c = straight_strip()
    p.pos[1] = -2.8
    c.decision = replace(n.fork(p), distance=35.0)
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None
    c.decision = replace(c.decision, distance=10.0)
    assert c.adjust(p, y, 0, path, 2.7, 0.0)["route_shift"] == pytest.approx(0.8)


def channel_nav(side, scale=1.0):
    p, nav, y, path, c = straight_strip((1, 0))
    edges = [replace(c.edges[0], length=8.0 * scale, radius=1.65)]
    for angle in [side * np.pi / 3, side * np.pi / 2]:
        e = edges[-1]
        edges.append(
            replace(
                e,
                start=e.start + e.direction * e.length,
                direction=np.array([np.cos(angle), np.sin(angle)]),
            )
        )
    nav.previous, nav.route = 0, [1, 2, 3]
    nav.roads = SimpleNamespace(section=lambda a, b: edges[a])
    nav.junction = lambda: None
    nav.approach = lambda _: None
    nav.fork = lambda _: None
    return p, nav, y, path, edges


@pytest.mark.parametrize("side", [-1, 1])
def test_preview_only_with_observed_forward_path_and_lane(side):
    p, n, y, path, edges = channel_nav(side)
    p.speed = 6.0
    p.pos[0] = 6.0
    req = RouteIntent({"route_feedback": True, "bend_preview": True, "beam": {"traffic": 0}})
    b = req.corridor(n, p, 2.8)
    assert isinstance(b, Bend)
    assert b.curvature == pytest.approx(side / 8.0)
    assert b.speed == pytest.approx(np.sqrt(3.0 * 8.0))
    assert b.adjust(p, y, 0, path[:3], 2.8, 0.0) is None
    y.details["edges"][0 if side > 0 else 1] = side * 2.0
    out = b.adjust(p, y, 0, path, 2.8, 0.0)
    assert out["route_shift"] == pytest.approx(1.05 * side)
    assert out["route_k"] * side > 0.0
    del y.details["edges"]
    assert b.adjust(p, y, 0, path, 2.8, 0.0) is None
    # Moving across the node should not lose the active curve's radius.
    n.previous, n.route = 1, [2, 3]
    p.pos[:2] = edges[1].start + 0.1 * edges[1].direction
    assert req.corridor(n, p, 2.8).curvature == pytest.approx(side / 8.0)
    n.route_version += 1
    assert req.corridor(n, p, 2.8).curvature != pytest.approx(side / 8.0)


def test_no_bend_preview_from_other_traffic_lanes_or_isolated_straight():
    p, n, _, _, edges = channel_nav(1)
    for counts in [(2, 0), (1, 1), (0, 1)]:
        edges[0] = replace(edges[0], lanes=counts)
        assert Channel.from_route(n) is None
    edges[0] = replace(edges[0], lanes=(1, 0), two_way=True)
    assert Channel.from_route(n) is None
    n.previous, n.route = 2, [3]
    assert Channel.from_route(n) is None


def test_preview_speeds_follow_radius_and_do_not_trigger_without_vision():
    for factor in (1.0, 1.5, 2.0):
        p, n, y, path, _ = channel_nav(-1, factor)
        p.pos[0] = 6.0 * factor
        b = Channel.from_route(n).preview(p, 12.0, 3.0, 5.0)
        assert b.speed == pytest.approx(np.sqrt(24.0 * factor))
        y.details = {}
        assert b.adjust(p, y, 0, path, 2.8, 0.02) is None
        req = RouteIntent({"route_feedback": True, "bend_preview": True, "beam": {"traffic": 3}})
        assert req.corridor(n, p, 2.8) is None


@pytest.mark.parametrize("side", [1, -1])
def test_front_axle_reaches_the_exit_before_the_rear_axle(side):
    p, _, y, path, c = straight_strip(lanes=(2, 0))
    e = replace(c.edges[0], start=np.array([21.0, 0.0]))
    transition = TurnExit({1}, e, side)
    assert transition.at(p, 1, 10.0, False) is None
    fit = transition.at(p, 1, 10.0, False, 2.7)
    out = fit.adjust(p, y, 0, path, 2.7, 0.01)
    assert out["route_shift"] == pytest.approx((2.0 - 1.05**2 / 2.0) * 0.17 * side)
    assert fit.adjust(p, y, 0, path[:9], 2.7, 0.01) is None
    p.pos[1] = 2.0 * side
    assert fit.adjust(p, y, 0, path, 2.7, 0.01) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_bend_speed_and_receiving_lane_can_overlap_without_stacking_shifts(side):
    p, _, y, path, c = straight_strip(lanes=(2, 0))
    receiving = replace(c.edges[0], start=np.array([9.0, 0.0]))
    link = replace(receiving, start=np.array([0.0, 0.4 * side]), lanes=(1, 0), radius=1.2)
    bend = Bend([link], 10.0, 5.0, side / 10.0, link, 0.0)
    initial = bend.adjust(p, y, 0, path, 2.7, 0.01)
    assert initial["route_shift"] == pytest.approx(0.15 * side)
    bend.receiving = TurnExit({1}, receiving, side).at(p, 1, 10.0, False)
    out = bend.adjust(p, y, 0, path, 2.7, 0.01)
    assert out["route_shift"] == pytest.approx((2.0 - 1.05**2 / 2.0) * side)
    assert out["bend_speed"] == initial["bend_speed"]
    assert out["route_k"] == bend.receiving.adjust(p, y, 0, path, 2.7, 0.01)["route_k"]
    bend.receiving = TurnExit({1}, receiving, -side).at(p, 1, 10.0, False)
    assert bend.adjust(p, y, 0, path, 2.7, 0.01) == initial


@pytest.mark.parametrize("side", [-1, 1])
def test_angled_exit_retains_the_original_action_only_when_a_visual_turn_supports_it(side):
    p, _, y, path, c = straight_strip(lanes=(2, 0))
    p.speed = 5.0
    forward = np.array([0.5, side * np.sqrt(0.75)])
    normal = np.array([-forward[1], forward[0]])
    road = replace(c.edges[0], start=14.0 * forward - 8.0 * side * normal, direction=forward)
    fit = TurnExit({1}, road, side).at(p, 1, 10.0, False, 2.7)
    y.action = (-0.07 * side * p.speed**2, 0.3)
    assert fit.adjust(p, y, 0, path, 2.7, 0.02 * side) is None
    path[:, 1] = 0.01 * side * path[:, 0] ** 2
    out = fit.adjust(p, y, 0, path, 2.7, 0.02 * side)
    assert 0.02 < out["route_k"] * side <= 0.07 + 1.0e-6
    assert fit.adjust(p, y, 0, path, 2.7, 0.08 * side) is None
    y.action = (0.1 * side, 0.3)
    assert fit.adjust(p, y, 0, path, 2.7, 0.02 * side) is None
    y.action = (-3.0 * side, 0.3)
    assert fit.adjust(p, y, 0, path, 2.7, 0.02 * side)["route_k"] * side < 0.5 / 6.0
    y.details["edges"][0 if side > 0 else 1] = side * 1.1
    assert fit.adjust(p, y, 0, path, 2.7, 0.02 * side) is None
    del y.details["edges"]
    assert fit.adjust(p, y, 0, path, 2.7, 0.02 * side) is None


@pytest.mark.parametrize("left,sign", [(True, 1), (False, -1)])
def test_narrowing_respects_both_predicted_camera_edges_and_direction(left, sign):
    p, _, plan, path, _ = straight_strip(left_traffic=left)
    wide = Section(np.zeros(2), np.array([1.0, 0.0]), 14.0, 7.4, True, (2, 2))
    narrow = replace(wide, start=np.array([14.0, 0.0]), radius=4.5, lanes=(1, 1))
    p.pos[1] = 5.0 * sign
    strip = Corridor([wide, narrow], 10.0, None, False, left)
    assert strip.adjust(p, plan, 0, path, 2.7, 0.01) is None
    strip.taper = narrow
    out = strip.adjust(p, plan, 0, path, 2.7, 0.01)
    assert 0.0 < -sign * out["route_shift"] < 1.0
    assert -sign * (out["route_k"] - 0.01) > 0.0
    # No extrapolation across a stopped or truncated visual trajectory.
    assert strip.adjust(p, plan, 0, path[:13], 2.7, 0.01) is None
    invalid = path.copy()
    invalid[12, 1] = np.nan
    assert strip.adjust(p, plan, 0, invalid, 2.7, 0.01) is None
    # Moving into the surviving carriageway already fits.
    p.pos[1] = 2.25 * sign
    assert strip.adjust(p, plan, 0, path, 2.7, 0.01) is None
    p.pos[1] = 5.0 * sign
    plan.details["edges"][1 if left else 0, :] = -0.95 * sign
    assert strip.adjust(p, plan, 0, path, 2.7, 0.01) is None


@pytest.mark.parametrize(
    "lanes,radius,bearing,expected",
    [
        ((1, 1), 4.5, (1.0, 0.0), True),
        ((2, 2), 6.5, (1.0, 0.0), False),
        ((1, 1), 8.0, (1.0, 0.0), False),
        ((1, 1), 3.7, (0.0, 1.0), False),
    ],
)
def test_taper_camera_prediction_requires_a_contracting_through_road(
    lanes, radius, bearing, expected
):
    p, n, _, _, _ = straight_strip()
    a = Section(np.zeros(2), np.array([1.0, 0.0]), 22.0, 7.4, True, (2, 2))
    b = replace(
        a, start=np.array([22.0, 0.0]), direction=np.array(bearing), radius=radius, lanes=lanes
    )
    n.previous, n.route = 0, [1, 2]
    n.junction = lambda: None
    n.fork = n.approach = lambda _: None
    n.roads = SimpleNamespace(section=lambda x, y: (a, b)[x])
    cfg = dict(route_feedback=True, taper_preview=True, beam={"traffic": 0})
    strip = RouteIntent(cfg).corridor(n, p, 2.7)
    assert (strip.taper is b) == expected
    cfg["beam"]["traffic"] = 1
    assert RouteIntent(cfg).corridor(n, p, 2.7) is None


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("left_traffic", [False, True])
def test_acquired_lane_needs_body_at_both_axles(side, left_traffic):
    from apex.guidance import lane_acquired

    p, n, _ = data(side)
    road = replace(n.approach(p).incoming, radius=7.4, two_way=True, lanes=(2, 2))
    advice = replace(n.approach(p), incoming=road)
    centre = road.lane_offset(side, left_traffic)
    p.pos = np.array([5.0, centre, 0.0])
    p.rotation = np.eye(3)
    assert lane_acquired(advice, p, 2.81, left_traffic)
    p.pos[1] += side
    assert not lane_acquired(advice, p, 2.81, left_traffic)
    p.pos[1] = centre + 0.4 * side
    p.rotation[:2, 0] = [np.sqrt(0.96), 0.2 * side]
    assert not lane_acquired(advice, p, 2.81, left_traffic)
    p.rotation[1, 0] *= -1.0
    assert lane_acquired(advice, p, 2.81, left_traffic)
    unknown = replace(advice, incoming=replace(road, lanes=(0, 0)))
    assert not lane_acquired(unknown, p, 2.81, left_traffic)


@pytest.mark.parametrize("side", [-1, 1])
def test_lane_change_releases_the_turn_once_and_cannot_reissue(side):
    req = RouteIntent(
        {
            "routing_desires": True,
            "route_feedback": True,
            "complete_changes": True,
            "beam": {"traffic": 0},
        }
    )
    p, n, plan = data(side)
    key = req.request(n, p, plan)[1]
    assert req.change == key[0]
    n.previous = 0
    n.roads = SimpleNamespace(section=lambda a, b: n.approach(p).incoming)
    n.fork = lambda _: None
    n.junction = lambda: SimpleNamespace(outgoing=n.approach(p).outgoing)
    p.pos = np.array([3.0, 0.0, 0.0])
    p.rotation = np.eye(3)
    assert req.corridor(n, p, 2.81).change
    p.pos[1] = 1.85 * side
    assert req.corridor(n, p, 2.81) is None
    assert req.change is None
    p.pos[1] = 0.0
    assert req.request(n, p, plan) == (0, None)
    assert req.corridor(n, p, 2.81) is None


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("left,sign", [(True, 1), (False, -1)])
def test_projected_margin_is_soft_and_bounded_by_visual_edges(side, left, sign):
    p, _, y, path, c = straight_strip(left_traffic=left)
    c.lane_margin = True
    p.pos[1] = sign * 2.0
    assert c.adjust(p, y, 0, path, 2.7, 0.01) is None
    gap = 2.0 - 0.95
    for fraction in (0.25, 0.5, 1.0, 2.0):
        distance = fraction * gap
        p.pos[1] = sign * 2.0 + side * distance
        out = c.adjust(p, y, 0, path, 2.7, 0.01)
        assert out["route_shift"] == pytest.approx(
            -side * distance * fraction**2 / (1.0 + fraction**2)
        )
        assert not out["lane_change"]
    y.details["edges"][1 if side > 0 else 0] = -side * 1.05
    assert c.adjust(p, y, 0, path, 2.7, 0.01)["route_shift"] == pytest.approx(-side * 0.1)
    assert c.adjust(p, y, 0, path[:8], 2.7, 0.01) is None
    y.details.clear()
    assert c.adjust(p, y, 0, path, 2.7, 0.01) is None


@pytest.mark.parametrize("lanes", [(2, 0), (2, 2), (1, 0)])
def test_projected_margin_does_not_merge_lanes_or_treat_one_way_as_two(lanes):
    p, _, y, path, c = straight_strip(lanes=lanes)
    p.pos[1] = c.edges[0].lane_offset(0) + 0.7
    c.lane_margin = True
    assert c.adjust(p, y, 0, path, 2.7, 0.01) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_forecast_does_not_follow_the_fork_approach_through_the_turn(side):
    from apex.navigation import Junction

    p, n, _ = data(side)
    fork = n.fork(p)
    ramp = fork.outgoing
    away = side * np.array([-ramp.direction[1], ramp.direction[0]])
    out = replace(ramp, start=ramp.start + ramp.length * ramp.direction, direction=away)
    j = Junction(replace(ramp), out, side)
    n.junction = lambda: j
    n.previous = 0
    n.roads = SimpleNamespace(section=lambda a, b: ramp if a == 0 else out)
    n.approach = lambda _: None
    n.fork = lambda _: replace(fork, distance=-float((p.pos[:2] - ramp.start) @ ramp.direction))
    p.rotation = np.eye(3)
    p.speed = 4.0
    req = RouteIntent({"route_feedback": True, "arc_preview": True, "beam": {"traffic": 0}})
    p.pos = np.r_[ramp.start + ramp.direction, 0.0]
    assert req.corridor(n, p, 2.81) is not None
    p.pos = np.r_[out.start - 4.0 * ramp.direction, 0.0]
    assert req.corridor(n, p, 2.81) is None
    # Another road of the same length and direction is not this fork.
    n.junction = lambda: replace(j, incoming=replace(ramp, start=ramp.start + away))
    assert req.corridor(n, p, 2.81) is not None
    # Keep a split toward the other side when a second turn is requested.
    n.junction = lambda: replace(j, side=-side)
    assert req.corridor(n, p, 2.81) is not None


@pytest.mark.parametrize("side", [-1, 1])
def test_occupied_lane_requires_both_axles_no_new_decision_and_map_continuity(side):
    p, n, y, path, c = straight_strip((2, 0))
    c.hold_lane = True
    p.pos[1] = 2.0 * side
    path[:, 1] = -0.18 * side * path[:, 0]
    out = c.adjust(p, y, 0, path, 2.7, 0.0)
    assert out["route_shift"] * side > 0.0 and out["occupied_lane"] == 0.5 * side
    # A branch, taper, split or an ongoing lane change overrides this
    # weak estimate. The current lane must not be used as a new desire.
    c.decision = n.approach(p)
    assert c.occupied_lane(p, 2.7, c.edges[0], 0.95) is None
    c.decision = None
    c.taper = c.edges[0]
    assert c.occupied_lane(p, 2.7, c.edges[0], 0.95) is None
    c.taper = None
    changed = replace(c.edges[0], lanes=(3, 0))
    c.edges.append(changed)
    assert c.occupied_lane(p, 2.7, changed, 0.95) is None
    c.edges.pop()
    p.rotation[1, 0] = -0.5 * side
    assert c.occupied_lane(p, 2.7, c.edges[0], 0.95) is None
    p.rotation = np.eye(3)
    p.pos[1] = 0.9 * side
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None
    p.pos[1] = 2.0 * side
    y.details.clear()
    assert c.adjust(p, y, 0, path, 2.7, 0.0) is None


@pytest.mark.parametrize("case", ["single", "two_lanes", "fork", "conflict", "stopped", "off"])
def test_traffic_correction_accepts_only_an_unambiguous_single_lane(case):
    from apex.navigation import RoadMap
    from apex.types import Pose

    roads = RoadMap(
        {
            "a": [[0.0, 0.0, 0.0], 2.0, ["b"], [[1, 0]]],
            "b": [
                [6.0, 0.0, 0.0],
                3.5,
                ["c", "d"] if case == "fork" else ["c"],
                [[1, 1], [1, 0]] if case == "fork" else [[2, 0] if case == "two_lanes" else [1, 1]],
            ],
            "c": [[50.0, 0.0, 0.0], 3.5, ["b"], [[1, 1]]],
            "d": [[40.0, 11.0, 0.0], 2.0, [], []],
        }
    )
    p = Pose(0.0, np.array([2.0, 0.0, 0.0]), np.eye(3), 0.0 if case == "stopped" else 8.0)
    nav = SimpleNamespace(
        previous=0, route=[1, 2], roads=roads, conflict=case == "conflict", desire=lambda p: 0
    )
    intent = RouteIntent(
        {
            "traffic_lane": case != "off",
            "route_feedback": True,
            "routing_desires": True,
            "lane_margin": True,
            "beam": {"traffic": 4},
        }
    )
    channel = intent.corridor(nav, p, 2.68)
    assert intent.request(nav, p, None) == (0, None)
    if case == "single":
        assert channel and not channel.change and not channel.decision
        assert [e.lanes for e in channel.edges] == [(1, 0), (1, 1)]
        assert channel.lane_margin
    else:
        assert channel is None
