"""Synthetic roads for the lane splits and reroutes found in city replays."""

from dataclasses import replace

import numpy as np
import pytest

from apex.guidance import RouteIntent, TurnExit
from apex.navigation import Navigator, RoadMap
from apex.types import Pose


def pose(x, y=0.0, heading=0.0, z=0.0):
    a = np.radians(heading)
    c, s = np.cos(a), np.sin(a)
    return Pose(
        0.0, np.array([x, y, z]), np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), 5.0
    )


def graph(points, links, multi=(), radius=4.0):
    return RoadMap(
        {
            str(i): [
                [*pt, 0.0],
                radius,
                list(map(str, edges)),
                [[2 if i in multi else 1, 0] for _ in edges],
            ]
            for i, (pt, edges) in enumerate(zip(points, links))
        }
    )


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("heading", [0.0, -73.0])
def test_fork_on_a_curve_uses_relative_branch_order_without_a_turn_request(side, heading):
    p = pose(87.0, -50.0, heading)
    points = p.world(
        np.array(
            [
                [-30.0, 0.0, 0.0],
                [18.0, 0.0, 0.0],
                [38.0, -8.0 * side, 0.0],
                [38.0, -14.0 * side, 0.0],
                [58.0, -16.0 * side, 0.0],
            ]
        )
    )
    nav = Navigator(graph(points[:, :2], [[1], [2, 3], [4], [], []]))
    nav.go(p, 4)
    split = nav.fork(p)
    assert split.side == side and split.distance == pytest.approx(18.0)
    assert np.allclose(split.outgoing.start, points[1, :2])
    assert np.allclose(split.alternative.start, split.outgoing.start)
    assert nav.fork(replace(p, pos=p.world(np.array([1.0, 0.0, 0.0])))).distance == pytest.approx(
        17.0
    )
    assert nav.desire(p) == 0 and nav.junction() is None
    assert nav.approach(p) is None
    after = replace(p, pos=points[1] + np.r_[split.outgoing.direction * 4.0, 0.0])
    nav.update(after)
    assert nav.fork(after).distance == pytest.approx(-4.0)
    nav.update(replace(p, pos=points[4]))
    assert nav.fork(p) is None


def test_multi_lane_approach_precedes_single_lane_connector_and_keeps_departure_axis():
    points = [
        (-80.0, 0.0),
        (-30.0, 0.0),
        (0.0, 0.0),
        (12.0, 3.0),
        (14.0, 8.0),
        (14.0, 12.0),
        (14.0, 40.0),
        (40.0, -3.0),
    ]
    nav = Navigator(graph(points, [[1], [2], [3, 7], [4], [5], [6], [], []], multi=(0, 1)))
    p = pose(-48.0, -2.0)
    nav.go(p, 6)
    approach = nav.approach(p)
    assert approach.side == 1 and approach.distance == pytest.approx(48.0)
    assert approach.incoming.lanes == (2, 0)
    assert np.allclose(approach.outgoing.direction, [0.0, 1.0])
    assert nav.approach_lane(p) == dict(side="left", in_lane=False)
    assert nav.approach_lane(pose(-40.0, 2.0))["in_lane"]
    assert nav.approach(pose(-40.0, -6.0)) is None
    assert nav.desire(p) == 0
    near = pose(-10.0, 2.0)
    nav.update(near)
    assert nav.desire(near) == 1
    key = nav.turn_node
    assert np.allclose(nav.junction().outgoing.direction, [0.0, 1.0])
    inside = pose(13.0, 5.0, 60.0)
    nav.update(inside)
    assert nav.desire(inside) == 1 and nav.turn_node == key
    assert nav.approach(inside) is None
    nav.route = []
    assert nav.fork(p) is None and nav.approach(p) is None


def test_through_lanes_beside_a_side_road_do_not_require_a_lane_change():
    nav = Navigator(
        graph(
            [(-40.0, 0.0), (0.0, 0.0), (40.0, 0.0), (25.0, -14.0)],
            [[1], [2, 3], [], []],
            multi=(0, 1),
        )
    )
    p = pose(-32.0, -2.0)
    nav.go(p, 2)
    assert nav.fork(p) is None and nav.approach_lane(p) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_internal_junction_link_does_not_send_opposing_keep_or_detour(side):
    p = pose(-14.0)
    roads = graph(
        [(-36.0, 0.0), (0.0, 0.0), (4.7, 0.0), (8.7, 4.0 * side), (30.0, 8.0 * side)],
        [[1], [2, 4], [3], [], [3]],
        radius=1.6,
    )
    nav = Navigator(roads)
    nav.go(p, 3)
    assert nav.fork(p) is None
    assert nav.desire(p) == (1 if side > 0 else 2)
    nav.update(pose(1.0, 0.0))
    midway = pose(5.2, 3.2 * side, 38.0 * side)
    assert roads.nearest_segment(midway.pos, midway.rotation[:, 0])[:2] == (1, 4)
    nav.update(midway)
    nav.update(pose(7.0, 2.3 * side, 45.0 * side))
    assert nav.reroutes == 0 and nav.route == [3]


def test_keep_side_remains_if_a_separate_turn_is_well_beyond_the_split():
    p = pose(-15.0)
    roads = graph(
        [(-36.0, 0.0), (0.0, 0.0), (45.0, 0.0), (51.0, 7.0), (50.0, 12.0)],
        [[1], [2, 4], [3], [], [3]],
        radius=2.0,
    )
    nav = Navigator(roads)
    nav.go(p, 3)
    assert nav.fork(p).side == -1
    assert nav.desire(p) == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_y_intersection_both_exits_ahead_can_be_separated_by_more_than_45(side):
    p = pose(-20.0)
    roads = graph(
        [(-35.0, 0.0), (0.0, 0.0), (17.0, side * 10.0), (27.0, side * 24.0), (19.0, -side * 8.0)],
        [[1], [0, 2, 4], [1, 3], [], []],
        radius=3.0,
    )
    nav = Navigator(roads)
    nav.go(p, 3)
    assert nav.fork(p).side == side
    assert nav.desire(p) == (1 if side > 0 else 2)
    assert nav.turn_node == 2


@pytest.mark.parametrize("side", [-1, 1])
def test_close_opposite_turn_is_requested_once_halfway_through_first(side):
    roads = graph(
        [
            (-24.0, 0.0),
            (0.0, 0.0),
            (9.0, side * 9.0),
            (9.0, side * 19.0),
            (17.0, side * 27.0),
            (28.0, side * 29.0),
            (9.0, side * 27.0),
        ],
        [[1], [0, 2], [1, 3], [2, 4, 6], [3, 5, 6], [], [3, 4]],
    )
    nav = Navigator(roads)
    p = pose(-10.0)
    nav.go(p, 5)
    first, second = (1, 2) if side > 0 else (2, 1)
    policy = RouteIntent(dict(anticipate_turns=True, beam={"traffic": 0}))
    code, key = policy.request(nav, p, None)
    assert code == first and key[1] == 2
    q = pose(3.0, side * 2.0, side * 32.0)
    nav.update(q)
    assert policy.request(nav, q, None) == (first, key)
    q = pose(7.0, side * 6.0, side * 57.0)
    nav.update(q)
    code, later = policy.request(nav, q, None)
    assert code == second and later[1] == 4
    assert nav.turn_node == 2 and nav.junction().side == side
    q = pose(9.0, side * 11.0, side * 88.0)
    nav.update(q)
    assert policy.request(nav, q, None) == (second, later)
    assert nav.junction().side == -side
    assert nav.preceding_junction().side == side
    nav.conflict = "inaccessible"
    assert nav.preceding_junction() is None


@pytest.mark.parametrize("side", [-1, 1])
def test_two_shallow_steps_beside_a_straight_alternative_form_one_turn(side):
    p = pose(-20.0)
    roads = graph(
        [(-40.0, 0.0), (0.0, 0.0), (10.0, 5.0 * side), (20.0, 17.0 * side), (36.0, 0.0)],
        [[1], [2, 4], [1, 3], [], []],
    )
    nav = Navigator(roads)
    nav.go(p, 3)
    assert nav.fork(p).side == side
    assert nav.desire(p) == (1 if side > 0 else 2)
    event = nav.last_pulse
    assert np.allclose(nav.junction().outgoing.start, roads.points[2, :2])
    inside = pose(6.0, 3.0 * side, 26.0 * side)
    nav.update(inside)
    assert (nav.turn_node, nav.desire(inside)) == event
    nav.go(p, 4)
    assert nav.desire(p) == 0


def test_rejoin_discards_oblique_connector_over_an_aligned_lane():
    roads = graph([(-50.0, 0.0), (50.0, 0.0), (-10.0, -12.0), (10.0, 8.0)], [[1], [], [3], []])
    p = pose(0.0, -2.0)
    assert roads.nearest_segment(p.pos, p.rotation[:, 0])[:2] == (2, 3)
    nav = Navigator(roads)
    nav.go(p, 1, rejoin=True)
    assert nav.previous == 0 and nav.route == [1]
    assert nav.remaining == pytest.approx(50.0)


def test_rejoin_does_not_double_back_to_the_missed_turn_across_the_splitter():
    roads = graph(
        [
            (-40.0, 0.0),
            (0.0, 0.0),
            (10.0, -10.0),
            (10.0, -60.0),
            (22.0, 0.0),
            (80.0, 0.0),
            (80.0, -60.0),
        ],
        [[1], [2, 4], [3], [], [2, 5], [6], [3]],
    )
    nav = Navigator(roads)
    nav.go(pose(-10.0), 3)
    assert nav.desire(pose(-10.0)) == 2
    nav.update(pose(2.0, -2.0, -45.0))
    assert nav.route[0] == 2
    nav.update(pose(20.0))
    assert nav.route == [4, 5, 6, 3] and nav.reroutes == 1
    assert nav.desire(pose(20.0)) == 0
    assert roads.path(4, 3) == [4, 2, 3]


def test_route_match_survives_a_closer_ramp_but_requires_forward_progress_on_same_level():
    roads = graph(
        [
            (-40.0, 0.0),
            (0.0, 0.0),
            (40.0, 0.0),
            (80.0, 0.0),
            (16.0, -2.0),
            (40.0, -22.0),
            (80.0, -22.0),
        ],
        [[1], [2, 4], [3], [], [5], [6], [3]],
    )
    nav = Navigator(roads)
    nav.go(pose(-20.0), 3)
    p = pose(16.0, -2.0)
    assert roads.nearest(p.pos, p.rotation[:, 0])[0] == 4
    nav.update(p)
    assert nav.reroutes == 0 and nav.route == [2, 3]
    assert nav.remaining == pytest.approx(64.0)
    assert roads.match_route(pose(16.0, -2.0, z=8.0), 1, [2, 3]) is None
    assert roads.match_route(pose(16.0, -2.0, heading=180.0), 1, [2, 3]) is None
    assert roads.match_route(pose(-10.0), 1, [2, 3]) is None
    nav.update(pose(34.0, -17.0, -40.0))
    assert nav.reroutes == 1 and nav.route == [5, 6, 3]


def test_real_departure_from_a_shallow_fork_recalculates_beyond_the_short_exit():
    roads = graph(
        [(-40.0, 0.0), (0.0, 0.0), (15.0, 0.0), (65.0, 0.0), (32.0, -12.0), (65.0, -12.0)],
        [[1], [2, 4], [3], [], [5], [3]],
    )
    nav = Navigator(roads)
    nav.go(pose(-20.0), 3)
    nav.update(pose(4.0))
    assert nav.reroutes == 0 and nav.fork(pose(4.0)).distance == -4.0
    nav.update(pose(17.0, -6.375, -20.0))
    assert nav.reroutes == 1 and nav.route == [4, 5, 3]
    assert not nav.conflict and not nav.blocked


@pytest.mark.parametrize("side", [-1, 1])
def test_new_destination_in_wide_lane_does_not_snap_to_adjacent_narrow_ramp(side):
    roads = graph(
        [(-22.0, 0.0), (25.0, 0.0), (65.0, 0.0), (-22.0, 5.0 * side), (25.0, 5.0 * side)],
        [[1], [2], [], [4], [2]],
    )
    roads.widths[3:] = 1.5
    nav = Navigator(roads)
    vehicle = pose(0.0, 2.8 * side)
    assert roads.nearest(vehicle.pos, vehicle.rotation[:, 0])[0] == 4
    nav.go(vehicle, 2)
    assert nav.previous == 0 and nav.route == [1, 2]
    nav.go(pose(0.0, 5.0 * side), 2)
    assert nav.previous == 3 and nav.route == [4, 2]


@pytest.mark.parametrize("via", [None, 3])
def test_compact_reversal_forbids_only_the_bad_approach_and_preserves_a_shared_exit(via):
    # A short one-way link has two bends separated by a shallow sample.
    # Another way around the block reaches the same mandatory exit safely.
    points = [
        (-40.0, 0.0),
        (0.0, 0.0),
        (4.0, 4.0),
        (6.0, 8.0),
        (-10.0, 8.0),
        (40.0, 0.0),
        (40.0, 40.0),
        (6.0, 40.0),
    ]
    roads = graph(points, [[1], [2, 5], [3], [4], [], [6], [7], [3]])
    nav = Navigator(roads)
    assert roads.path(1, 4) == [1, 2, 3, 4]
    nav.go(pose(-12.0), 4, via=via)
    assert nav.route == [1, 5, 6, 7, 3, 4]
    assert not nav.blocked and not nav.conflict
    # Without a legal alternative, keep the conflict visible to supervision.
    roads.links[1] = [2]
    nav.go(pose(-12.0), 4, via=via)
    assert nav.conflict and nav.desire(pose(-12.0)) == 0


def test_shorter_ban_cannot_hide_inside_a_longer_partial_match():
    roads = graph(
        [(-40.0, 0.0), (0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)], [[1], [2], [3], [4], []]
    )
    with pytest.raises(ValueError):
        roads.path(1, 3, previous=0, forbidden={(0, 1, 2, 3, 4), (1, 2, 3)})


@pytest.mark.parametrize("side", [-1, 1])
def test_turn_finishes_in_first_lane_of_wider_carriageway(side):
    points = [(-40.0, 0.0), (0.0, 0.0), (5.0, 10.0 * side), (8.0, 30.0 * side), (8.0, 70.0 * side)]
    roads = graph(points, [[1], [2], [3], [4], []], multi=(3,))
    nav = Navigator(roads)
    nav.go(pose(-12.0), 4)
    assert TurnExit.from_route(nav) is None
    nav.desire(pose(-12.0))
    exit_lane = TurnExit.from_route(nav)
    assert exit_lane and exit_lane.side == side
    assert exit_lane.at(pose(6.0, 0.0, side * 90), 1, 10.0, False) is None
    assert exit_lane.at(pose(6.0, 22.0 * side, side * 90), 2, 10.0, False).lane == 2.0 * side
    assert exit_lane.at(pose(6.0, 35.0 * side, side * 90), 3, 10.0, False)
    assert exit_lane.at(pose(6.0, 35.0 * side, side * 90), 0, 10.0, False) is None
    assert exit_lane.at(pose(6.0, 35.0 * side, -side * 90), 3, 10.0, False) is None
    assert exit_lane.at(pose(10.0, 35.0 * side, side * 90), 3, 10.0, False) is None
    assert exit_lane.at(pose(6.0, 45.0 * side, side * 90), 3, 10.0, False) is None
    roads.links[2].append(4)
    assert TurnExit.from_route(nav) is None
    roads.links[2].pop()
    roads._lanes[2, 3] = 1, 1
    assert TurnExit.from_route(nav) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_median_wider_than_junction_breaks_a_chain_of_same_side_turns(side):
    # The first two segments form the turn pocket. Each pair of bends is
    # close, yet the far carriageway has its own separate, later decision.
    points = [(-40.0, 0.0), (0.0, 0.0), (7.0, 7.0 * side), (7.0, 17.0 * side), (-28.0, 17.0 * side)]
    roads = graph(points, [[1], [2], [3], [4], []])
    nav = Navigator(roads)
    nav.go(pose(-10.0), 4)
    assert nav.maneuvers[1] == (2, 90.0 * side)
    assert nav.maneuvers[3] == (3, 90.0 * side)
    assert not nav.conflict
    roads.points[3:, 1] -= side * 4.0
    nav.go(pose(-10.0), 4)
    assert nav.conflict and nav.desire(pose(-10.0)) == 0


def test_common_endpoint_does_not_consume_a_parallel_aisle():
    # The branch 4 -> 3 has the same endpoint as the planned 2 -> 3.
    roads = graph(
        [(-35.0, 0.0), (0.0, 0.0), (0.0, 50.0), (20.0, 50.0), (20.0, 0.0), (50.0, 50.0)],
        [[1], [2, 4], [3], [5], [3], []],
    )
    nav = Navigator(roads)
    nav.go(pose(-8.0), 5, via=2)
    assert nav.route == [1, 2, 3, 5]
    nav.update(pose(20.0, 12.0, 90.0), recalc=False)
    assert nav.route == [1, 2, 3, 5]
    nav.update(pose(20.0, 12.0, 90.0))
    assert nav.reroutes == 1 and nav.previous == 4 and nav.route == [3, 5]


@pytest.mark.parametrize("side", [-1, 1])
def test_separated_two_way_crossroads_allow_two_turns_around_a_block(side):
    roads = graph(
        [
            (-35.0, 0.0),
            (0.0, 0.0),
            (0.0, 14.0 * side),
            (-40.0, 14.0 * side),
            (52.0, 0.0),
            (64.0, 14.0 * side),
        ],
        [[1], [0, 2, 4], [1, 3, 5], [2], [1, 5], [4, 2]],
    )
    nav = Navigator(roads)
    nav.go(pose(-10.0), 3)
    assert nav.route == [1, 2, 3] and not nav.conflict
    roads.links[3] = []  # opposing one-way carriageway
    nav.go(pose(-10.0), 3)
    assert nav.route == [1, 4, 5, 2, 3]


@pytest.mark.parametrize("side", [-1, 1])
def test_one_way_slip_lane_cannot_bypass_a_reversal_from_the_same_approach(side):
    # After rejecting 1 -> 2 -> 5, the shortest path goes one carriageway
    # farther at 3 and takes a slip lane intended for traffic coming from 9.
    points = [
        (-50.0, 0.0),
        (0.0, 0.0),
        (6.0, 6.0 * side),
        (6.0, 14.0 * side),
        (-3.0, 14.0 * side),
        (-40.0, 14.0 * side),
        (70.0, 0.0),
        (70.0, 47.0 * side),
        (-40.0, 47.0 * side),
        (6.0, 60.0 * side),
    ]
    roads = graph(points, [[1], [2, 6], [3, 5], [2, 4, 9], [5], [], [7], [8], [5], [3]])
    nav = Navigator(roads)
    nav.go(pose(-15.0), 5)
    assert nav.route == [1, 6, 7, 8, 5]
    nav.go(pose(6.0, 31.0 * side, -90.0 * side), 5)
    assert nav.route == [3, 4, 5] and not nav.conflict


@pytest.mark.parametrize("side", [-1, 1])
def test_entry_lane_residual_releases_as_the_visual_forecast_enters_the_crossing(side):
    roads = graph(
        [(-90.0, 0.0), (0.0, 0.0), (0.0, 45.0 * side), (40.0, 0.0)],
        [[1], [2, 3], [], []],
        multi=(0,),
    )
    nav = Navigator(roads)
    policy = RouteIntent(dict(routing_desires=True, route_feedback=True, beam={"traffic": 0}))
    far = pose(-34.0, -2.0 * side)
    nav.go(far, 2)
    policy.change = policy.key(nav, nav.approach(far))
    assert policy.corridor(nav, far, 2.81).change
    near = pose(-7.0, 2.0 * side)
    nav.update(near)
    nav.desire(near)
    assert nav.junction() is not None
    assert policy.corridor(nav, near, 2.81) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_one_way_ramp_crossing_the_driven_lane_is_not_the_only_origin(side):
    # The centre of the adjacent through lane and the slip road coincide
    # here. The selected goal is straight ahead on a two-way carriageway.
    roads = RoadMap(
        {
            "a": [[0.0, 0.0, 0.0], 4.0, ["b", "c"], [[1, 1], [1, 0]]],
            "b": [[25.0, 0.0, 0.0], 4.0, ["d"], [[1, 1]]],
            "c": [[10.0, side * 4.0, 0.0], 2.0, ["e"], [[1, 0]]],
            "d": [[40.0, 0.0, 0.0], 4.0, [], []],
            "e": [[45.0, side * 35.0, 0.0], 2.0, ["d"], [[1, 0]]],
        }
    )
    p = pose(5.0, 2.0 * side)
    assert roads.nearest_segment(p.pos, p.rotation[:, 0])[:2] == (0, 2)
    nav = Navigator(roads, left_traffic=side > 0)
    nav.go(p, 3)
    assert nav.previous == 0 and nav.route == [1, 3]
    assert nav.remaining == pytest.approx(35.0)
    p = pose(10.0, 4.0 * side, side * 23.0)
    nav.go(p, 3)
    assert nav.route[-2:] == [4, 3]


@pytest.mark.parametrize("side", [-1, 1])
def test_each_exit_remains_available_within_shared_pavement(side):
    roads = graph(
        [(0.0, 0.0), (25.0, 0.0), (24.0, side * 4.0), (55.0, 0.0), (54.0, side * 16.0)],
        [[1, 2], [3], [4], [], []],
        radius=2.0,
    )
    p = pose(5.0, 0.65 * side)
    assert roads.nearest_segment(p.pos, p.rotation[:, 0])[:2] == (0, 2)
    nav = Navigator(roads)
    nav.go(p, 3)
    assert nav.route == [1, 3]
    nav.go(p, 4)
    assert nav.route == [2, 4]
    # The other road is no longer reachable outside the common footprint.
    with pytest.raises(ValueError):
        nav.go(pose(20.0, 3.4 * side, side * 10.0), 3)


def test_connected_short_map_pieces_inside_the_split_remain_reachable():
    roads = graph(
        [(0.0, 0.0), (4.0, 0.25), (7.0, 0.5), (10.0, 1.0), (20.0, 0.0), (30.0, 0.0), (40.0, 12.0)],
        [[1, 4], [2], [3], [6], [5], [], []],
        radius=2.0,
    )
    nav = Navigator(roads)
    p = pose(8.0, 0.65, 7.0)
    assert roads.nearest_segment(p.pos, p.rotation[:, 0])[:2] == (2, 3)
    nav.go(p, 5)
    assert nav.previous == 0 and nav.route == [4, 5]
    nav.go(p, 6)
    assert nav.previous == 2 and nav.route == [3, 6]


def test_shorter_path_does_not_jump_to_a_parallel_road_or_another_level():
    roads = graph(
        [(-10.0, 0.0), (10.0, 0.0), (-10.0, 1.5), (10.0, 1.5), (30.0, 10.0), (30.0, 100.0)],
        [[1], [5], [3], [4], [], [4]],
        radius=3.0,
    )
    nav = Navigator(roads)
    nav.go(pose(0.0), 4)
    assert nav.route == [1, 5, 4]
    roads = RoadMap(
        {
            "a": [[0.0, 0.0, 0.0], 2.0, ["b", "c"], [[1, 0], [1, 0]]],
            "b": [[40.0, 1.0, 0.0], 2.0, ["e"], [[1, 0]]],
            "c": [[40.0, 0.0, 10.0], 2.0, ["d"], [[1, 0]]],
            "d": [[45.0, 0.0, 10.0], 2.0, [], []],
            "e": [[100.0, 1.0, 0.0], 2.0, ["d"], [[1, 0]]],
        }
    )
    nav = Navigator(roads)
    nav.go(pose(30.0, 0.75), 3)
    assert nav.route == [1, 4, 3]


@pytest.mark.parametrize("side", [-1, 1])
def test_maneuver_cost_avoids_a_short_zigzag_without_changing_distance_or_access(side):
    roads = graph(
        [
            (-20.0, 0.0),
            (0.0, 0.0),
            (10.0, 2.0 * side),
            (20.0, -2.0 * side),
            (30.0, 2.0 * side),
            (40.0, 0.0),
            (50.0, 0.0),
            (20.0, 7.0 * side),
        ],
        [[1], [2, 7], [3], [4], [5], [6], [], [6]],
    )
    assert roads.path(1, 6, previous=0) == [1, 2, 3, 4, 5, 6]
    assert roads.path(1, 6, previous=0, wheelbase=2.8) == [1, 7, 6]
    # The short link can still be selected explicitly or as the only option.
    assert roads.path(1, 6, previous=0, wheelbase=2.8, via=3) == [1, 2, 3, 4, 5, 6]
    assert roads.path(1, 6, {(7, 6)}, previous=0, wheelbase=2.8) == [1, 2, 3, 4, 5, 6]
    n = Navigator(roads, maneuver_cost=True)
    n.go(pose(-15.0), 6)
    assert n.route == [1, 7, 6]
    assert n.remaining == pytest.approx(15.0 + np.hypot(20.0, 7.0) + np.hypot(30.0, 7.0))


def test_heading_penalty_is_continuous_across_angle_wrap():
    roads = graph([(10.0, 0.0), (0.0, 0.1), (-10.0, 0.0)], [[1], [2], []])
    assert roads.change_of_heading(0, 1, 2) == pytest.approx(2.0 * np.arctan(0.01))
    assert roads.change_of_heading(-1, 1, 2) == 0.0


@pytest.mark.parametrize("scale", [0.1, 2.8, 6.0])
def test_reverse_search_matches_directional_astar_and_respects_constraints(scale):
    # A short zigzag and a longer detour with a flatter approach. Forcing
    # a waypoint at the start is a no-op that exercises the A* fallback.
    g = graph(
        [
            (-20.0, 0.0),
            (0.0, 0.0),
            (10.0, 2.0),
            (20.0, -2.0),
            (30.0, 2.0),
            (40.0, 0.0),
            (50.0, 0.0),
            (20.0, 7.0),
            (55.0, 20.0),
            (61.0, 0.0),
        ],
        [[1], [2, 7], [3], [4], [5], [6], [8, 9], [6], [9], []],
    )
    for wheelbase in [scale, 2.81, 0.1, scale]:
        for goal in [6, 9, 8, 1, 6]:
            fast = g.path(1, goal, previous=0, wheelbase=wheelbase)
            assert fast == g.path(1, goal, previous=0, wheelbase=wheelbase, via=1)
    assert g.path(1, 6, {(7, 6)}, previous=0, wheelbase=6.0) == [1, 2, 3, 4, 5, 6]
    assert g.path(1, 6, previous=0, wheelbase=6.0, forbidden={(1, 7, 6)}) == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        g.path(1, 0, previous=0, wheelbase=scale)
    with pytest.raises(ValueError):
        g.path(6, 1, previous=7, wheelbase=scale)
    with pytest.raises(ValueError):
        g.path(1, 6, previous=0, wheelbase=-1.0)


@pytest.mark.parametrize("heading", [0.0, 25.0, -25.0])
def test_rejoin_waits_for_forward_evidence_instead_of_routing_against_traffic(heading):
    # The only close segment is a one-way road pointing west, with a
    # long legal detour to the same destination. We are still going east.
    roads = graph(
        [
            (-40.0, 0.0),
            (50.0, 0.0),
            (80.0, 0.0),
            (42.0, 12.0),
            (-20.0, 12.0),
            (-20.0, 45.0),
            (80.0, 45.0),
        ],
        [[1], [2], [], [4], [5], [6], [2]],
        radius=3.0,
    )
    nav = Navigator(roads)
    nav.go(pose(-10.0), 2)
    nav.last_pulse = (1, 1)
    version = nav.route_version
    for y in (10.0, 12.0, 11.0):
        p = pose(0.0, y, heading)
        assert roads.nearest_segment(p.pos, p.rotation[:, 0])[:2] == (3, 4)
        nav.update(p)
        assert nav.reroutes == 0 and nav.route_version == version
        assert nav.last_pulse == (1, 1) and not nav.conflict
    nav.update(pose(15.0, 0.0))
    assert nav.previous == 0 and nav.route == [1, 2]
    assert nav.remaining == pytest.approx(65.0)
    # Same position, but now actually taking that road in its legal direction.
    nav.update(pose(0.0, 12.0, 180.0))
    assert nav.previous == 3 and nav.route == [4, 5, 6, 2]
    assert nav.reroutes == 1 and nav.route_version == version + 1


def test_rejoin_still_reports_an_unreachable_destination_on_a_forward_lane():
    roads = graph(
        [(-40.0, 0.0), (50.0, 0.0), (80.0, 0.0), (-20.0, 12.0), (42.0, 12.0)],
        [[1], [2], [], [4], []],
        radius=3.0,
    )
    nav = Navigator(roads)
    nav.go(pose(-10.0), 2)
    nav.update(pose(0.0, 12.0))
    assert nav.conflict and nav.reroutes == 0


def channel(side, *, throat=10.0, connector=9.0, multi=False, heading=0.0, back=6.0, branch=27.0):
    """Single approach followed by a short fork and the main road axis."""
    p = replace(pose(157.0, 41.0, heading), speed=0.0)
    a = np.deg2rad(side * branch)
    x, y = back + throat + connector * np.cos(a), connector * np.sin(a)
    pts = [
        (-36.0, 0.0),
        (back, 0.0),
        (back + throat, 0.0),
        (x, y),
        (x, y + 32.0 * side),
        (back + throat + 12.0, -7.0 * side),
    ]
    world = p.world(np.c_[pts, np.zeros(len(pts))])
    data = {}
    for i, edges in enumerate([[1], [2], [3, 5], [4], [], []]):
        radius = 1.75 if i <= 1 else 4.0
        lanes = [1 if i <= 1 and not multi else 2, 0]
        data[str(i)] = [world[i], radius, [str(k) for k in edges], [lanes] * len(edges)]
    nav = Navigator(RoadMap(data))
    nav.go(p, 4)
    return nav, p


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("heading", [0.0, -52.0, 110.0])
def test_one_turn_request_from_a_short_channel_across_a_split(side, heading):
    nav, p = channel(side, heading=heading)
    assert nav.fork(p).side == side and nav.turn_distance > 24.0
    assert not nav.desire(p, wheelbase=2.81, arc_preview=True, lane_preview=True)
    intent = RouteIntent(dict(timed_turns=True, fork_turn_preview=True))
    code, key = intent.request(nav, p, None)
    assert code == (1 if side > 0 else 2) and key[1] == nav.turn_node
    q = replace(p, pos=p.world(np.array([9.0, 0.0, 0.0])), speed=1.1)
    nav.update(q)
    assert intent.request(nav, q, None) == (code, key)
    nav.conflict = "unavailable"
    assert intent.request(nav, q, None) == (0, None)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "options",
    [dict(throat=51.0), dict(connector=52.0), dict(multi=True), dict(back=21.0), dict(branch=-7.0)],
)
def test_no_early_turn_across_other_roads_or_an_opposing_stem(side, options):
    nav, p = channel(side, **options)
    assert nav.turn_node is not None
    assert not nav.desire(p, wheelbase=2.81, fork_turn_preview=True)
    assert nav.last_pulse is None


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("back,announced", [(9.0, False), (6.0, True)])
def test_channel_distance_does_not_add_far_lane_preview_a_second_time(side, back, announced):
    nav, p = channel(side, back=back)
    intent = RouteIntent(
        dict(timed_turns=True, lane_preview=True, arc_preview=True, fork_turn_preview=True)
    )
    assert bool(intent.request(nav, p, None)[0]) == announced


def square_turn(side=1, left_traffic=False, length=68.0, enabled=True):
    points = [
        [-30.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, side * length, 0.0],
        [0.0, side * (length + 50.0), 0.0],
    ]
    roads = RoadMap(
        {
            str(i): [point, 4.0, list(map(str, edges)), [[1, 1]] * len(edges)]
            for i, (point, edges) in enumerate(zip(points, ([1], [0, 2], [1, 3], [2])))
        }
    )
    nav = Navigator(roads, left_traffic=left_traffic, release_exits=enabled)
    y = 2.0 if left_traffic else -2.0
    p = pose(-12.0, y)
    nav.go(p, 3)
    assert nav.desire(p) == (1 if side == 1 else 2)
    assert nav.junction() is not None
    return nav, -side * y


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("left_traffic", [False, True])
@pytest.mark.parametrize("length", [14.0, 91.0])
def test_exit_fit_ends_when_lane_is_acquired_independently_of_map_spacing(
    side, left_traffic, length
):
    nav, x = square_turn(side, left_traffic, length)
    version = nav.route_version
    p = pose(x, 6.0 * side, 90.0 * side)
    nav.update(p)
    assert nav.previous == 1 and nav.route == [2, 3]
    assert nav.junction() is None and nav.last_pulse is None
    assert not nav.desire(p) and nav.route_version == version
    c = RouteIntent(dict(beam=dict(traffic=0), route_feedback=True, lane_margin=True))
    assert c.corridor(nav, p, 2.81, left_traffic).lane_margin
    # A subsequent drift must not summon the prior turn.
    nav.update(pose(0.0, 8.0 * side, 112.0 * side))
    assert nav.junction() is None and nav.reroutes == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_exit_stays_active_with_unfinished_turn_or_another_lane(side):
    nav, x = square_turn(side)
    nav.update(pose(x, 5.0 * side, 90.0 * side), recalc=False)
    assert nav.last_pulse is None
    nav.last_pulse = (1, 1 if side == 1 else 2)
    for p in (
        pose(x, 0.4 * side, 90.0 * side),
        pose(-x, 6.0 * side, 90.0 * side),
        pose(x, 6.0 * side, 55.0 * side),
        pose(x, 6.0 * side, -90.0 * side),
        pose(x, 72.0 * side, 90.0 * side),
    ):
        assert not nav._exit_acquired(p)
    assert nav._exit_acquired(pose(x, 6.0 * side, 90.0 * side))
    nav.junctions[1] = replace(
        nav.junctions[1], outgoing=replace(nav.junctions[1].outgoing, lanes=(2, 0), two_way=False)
    )
    assert not nav._exit_acquired(pose(x, 6.0 * side, 90.0 * side))
    nav, x = square_turn(side, enabled=False)
    nav.update(pose(x, 7.0 * side, 90.0 * side))
    assert nav.junction() is not None


def test_a_full_wheelbase_in_reverse_on_a_one_way_road_is_a_conflict():
    roads = graph(
        [
            (-40.0, 0.0),
            (50.0, 0.0),
            (80.0, 0.0),
            (42.0, 12.0),
            (-20.0, 12.0),
            (-20.0, 45.0),
            (80.0, 45.0),
        ],
        [[1], [2], [], [4], [5], [6], [2]],
        radius=3.0,
    )
    nav = Navigator(roads)
    nav.go(pose(-10.0), 2)
    version = nav.route_version
    for i, x in enumerate((0.0, 1.5, 2.77)):
        nav.update(replace(pose(x, 12.0), t=i * 0.2))
        assert not nav.conflict
    nav.update(replace(pose(3.0, 12.0), t=0.6))
    assert nav.conflict.startswith("Contresens")
    assert nav.route_version == version and not nav.reroutes
    for i, x in enumerate((2.999, 2.77, 2.76, 2.6)):
        nav.update(replace(pose(x, 12.0), t=0.7 + i * 0.06, speed=0.0))
        assert nav.conflict.startswith("Contresens")
        assert nav._reverse_fix[1] == 42.0
    nav.update(replace(pose(2.999, 12.0, 180.0), t=1.0))
    assert not nav.conflict and nav.reroutes == 1 and nav._reverse_fix is None


@pytest.mark.parametrize(
    "heading,z,y", [(-82.0, 0.0, 0.0), (80.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, 0.0, 3.1)]
)
def test_crossing_or_overpass_is_not_wrong_way_progress(heading, z, y):
    roads = graph([(42.0, 0.0), (-20.0, 0.0)], [[1], []], radius=3.0)
    assert roads.oncoming_station(pose(0.0, y, heading, z), 0, 1, 2.81) is None


def test_reverse_evidence_requires_a_directed_road_and_both_axles():
    for links in ([[1], [0]], [[1], []]):
        roads = graph([(42.0, 0.0), (-20.0, 0.0)], links, radius=3.0)
        assert roads.oncoming_station(pose(40.0), 0, 1, 2.81) is None
        assert (roads.oncoming_station(pose(0.0), 0, 1, 2.81) is None) == bool(links[1])
    roads._lanes.clear()
    assert roads.oncoming_station(pose(0.0), 0, 1, 2.81) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_turn_reminder_belongs_to_the_approach_even_in_motion(side):
    from apex.supervision import Supervisor

    sup = Supervisor(dict(timed_turns=True))
    nav, x = square_turn(side)
    sup.nav = nav
    start = pose(-10.0, -2.0)
    nav.update(start)
    a = sup.model_sample(start, {})
    assert a.approaching and not a.standstill and a.desire == (1 if side == 1 else 2)
    assert not sup.model_sample(start, {}, observing=True).approaching
    assert not nav.before_turn(start, 77)
    nose_over = pose(-6.0, -2.0)
    nav.update(nose_over)
    b = sup.model_sample(nose_over, {})
    assert a.maneuver == b.maneuver and not b.approaching
    nav.conflict = "lost"
    assert not nav.before_turn(start, 1)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("maneuver_cost", [False, True])
def test_missed_exit_can_return_on_the_same_road_after_a_forward_loop(side, maneuver_cost):
    # The only legal route uses B -> A later, after returning to B from E.
    # Permanently excluding B -> A makes the whole goal unreachable.
    roads = graph(
        [
            (0.0, 0.0),
            (25.0, 0.0),
            (65.0, 0.0),
            (65.0, 40.0 * side),
            (25.0, 40.0 * side),
            (-40.0, 0.0),
        ],
        [[1, 5], [0, 2], [3], [4], [1], []],
        radius=2.0,
    )
    n = Navigator(roads, maneuver_cost=maneuver_cost)
    p = pose(12.0)
    n.go(p, 5, rejoin=True)
    assert n.previous == 0 and n.route == [1, 2, 3, 4, 1, 0, 5]
    assert n.reroutes == 1 and not n.conflict and not n.blocked
    with pytest.raises(ValueError):
        n._search(p, 0, 1, 5, {(1, 0)}, None, True)
    with pytest.raises(ValueError):
        n._search(p, 0, 1, 5, {(2, 3)}, None, True)


def divided_split(sign, *, shift=0.0, island=4.0, competitor=False):
    """Two-way road whose one-way continuation follows the actual lane."""
    data = {
        "a": [[-50.0, 0.0, 0.0], 4.0, ["b"], [[1, 1]]],
        "b": [[0.0, 0.0, 0.0], 4.0, ["a", "c"], [[1, 1], [1, 1]]],
        "c": [[8.0, -4.0 * sign, 0.0], island, ["b", "d", "f"], [[1, 1], [1, 0], [1, 1]]],
        "d": [[12.0, (-2.0 + shift) * sign, 0.0], 2.0, ["e"], [[1, 0]]],
        "e": [[45.0, (-2.0 + shift) * sign, 0.0], 2.0, [], []],
        "f": [[24.0, -13.0 * sign, 0.0], 4.0, ["c"], [[1, 1]]],
    }
    if competitor:
        data["b"][2].append("f")
        data["b"][3].append([1, 0])
    nav = Navigator(RoadMap(data), left_traffic=sign < 0)
    p = pose(-15.0, -2.0 * sign)
    nav.go(p, 4)
    return nav, p


@pytest.mark.parametrize("side", [-1, 1])
def test_aligned_lane_through_divided_split_preserves_route_and_skips_false_turn(side):
    nav, p = divided_split(side)
    assert nav.route == [1, 2, 3, 4]
    assert set(nav.through_lanes) == {(1, 2), (2, 3)}
    assert nav.next_turn is None and not nav.desire(p) and not nav.junction()
    assert nav.roads.section(1, 2).direction[1] * side < 0.0
    req = RouteIntent({"traffic_lane": True, "route_feedback": True, "beam": {"traffic": 4}})
    for x in (-5.0, 1.0, 7.0, 10.0):
        q = pose(x, -2.0 * side)
        nav.update(q)
        assert not nav.desire(q) and not nav.conflict
        corridor = req.corridor(nav, q, 2.7, left_traffic=side < 0)
        assert corridor and all(np.allclose(e.direction, [1.0, 0.0]) for e in corridor.edges)
    nav.finish()
    assert not nav.through_lanes


@pytest.mark.parametrize("change", [{"shift": 1.5}, {"island": 2.4}, {"competitor": True}])
def test_a_real_turn_or_blocked_chord_is_not_simplified(change):
    nav, p = divided_split(1, **change)
    assert not nav.through_lanes
    assert nav.next_turn == "left" and nav.desire(p) == 1


@pytest.mark.parametrize("side", [-1, 1])
def test_one_way_fork_with_traffic_previews_selected_arm_without_changing_lanes(side):
    from apex.guidance import DESIRES

    p = pose(-6.0)
    nav = Navigator(
        graph(
            [(-25.0, 0.0), (0.0, 0.0), (25.0, 4.0 * side), (25.0, -6.0 * side)],
            [[1], [2, 3], [], []],
            radius=2.0,
        )
    )
    nav.go(p, 2)
    intent = RouteIntent(
        dict(traffic_lane=True, route_feedback=True, routing_desires=True, beam={"traffic": 4})
    )
    request, key = intent.request(nav, p, None)
    assert DESIRES[request] == ("keepLeft" if side == 1 else "keepRight")
    assert key and intent.request(nav, p, None) == (0, None)
    corridor = intent.corridor(nav, p, 2.7)
    assert corridor and not corridor.change and len(corridor.edges) == 2
    assert corridor.edges[-1].direction[1] * side > 0.0
    nav.conflict = "missing"
    assert intent.corridor(nav, p, 2.7) is None
    assert intent.request(nav, p, None) == (0, None)


@pytest.mark.parametrize("side", [-1, 1])
def test_slow_approach_can_announce_a_continuous_one_way_bend(side):
    nav = Navigator(
        graph(
            [(-40.0, 0.0), (0.0, 0.0), (4.0, 4.0 * side), (4.0, 18.0 * side)],
            [[1], [2], [3], []],
            radius=1.8,
        )
    )
    p = pose(-17.0)
    p = replace(p, speed=0.1)
    nav.go(p, 3)
    assert not nav.desire(p, wheelbase=2.7, entry_preview="tangent")
    assert nav.desire(p, wheelbase=2.7, entry_preview="channel") == (1 if side > 0 else 2)


def test_one_way_preview_cannot_jump_an_intervening_choice():
    nav = Navigator(
        graph(
            [(-40.0, 0.0), (-6.0, 0.0), (0.0, 0.0), (4.0, 4.0), (4.0, 18.0), (18.0, -7.0)],
            [[1], [2, 5], [3], [4], [], []],
            radius=1.8,
        )
    )
    p = replace(pose(-17.0), speed=0.1)
    nav.go(p, 4)
    assert not nav.desire(p, wheelbase=2.7, entry_preview="channel")
