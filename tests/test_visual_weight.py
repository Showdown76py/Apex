import numpy as np
import pytest

from apex.control import visual_weight
from apex.navigation import Navigator, RoadMap
from apex.types import Pose


def scenario(side, angle=0.0, shift=(0.0, 0.0), distance=14.0):
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pose = Pose(0.0, np.array([*shift, 0.0]), rot, 4.0)
    arc = np.linspace(0.0, np.pi / 2, 33)
    world = pose.world(10.0 * np.stack((np.sin(arc), side * (1.0 - np.cos(arc)), arc * 0), axis=-1))
    start, end = pose.world(np.array([[distance, 0.0, 0.0], [distance, side * 40.0, 0.0]]))
    roads = RoadMap({"a": [start, 4.0, ["b"]], "b": [end, 4.0, ["a"]]})
    nav = Navigator(roads)
    nav.route = [0, 1]
    return pose, world, nav


@pytest.mark.parametrize("side", [-1, 1])
def test_map_only_weights_network_outputs_even_when_both_miss(side):
    p, world, nav = scenario(side)

    def blend(a, b):
        w = visual_weight(p, world, nav.sections(), 2.81, a * side, b * side)
        assert 0.0 <= w <= 1.0
        return a + w * (b - a)

    assert 0.03 < blend(0.03, 0.12) < 0.12
    assert blend(0.01, 0.02) == pytest.approx(0.02)
    assert blend(0.18, 0.24) == pytest.approx(0.18)
    assert blend(0.0, 0.0) == 0.0
    assert blend(0.04, 0.04) == 0.04


@pytest.mark.parametrize("side", [-1, 1])
def test_relative_geometry_only_and_traffic_convention(side):
    def weight(s, angle, shift, traffic):
        p, world, nav = scenario(s, angle, shift)
        return visual_weight(p, world, nav.sections(), 2.81, s * 0.03, s * 0.12, traffic)

    expected = weight(side, 0.0, (0.0, 0.0), False)
    assert weight(side, -1.6, (200.0, -50.0), False) == pytest.approx(expected)
    assert weight(-side, 0.7, (34.0, 57.0), True) == pytest.approx(expected)
    assert weight(side, 0.3, (49.0, 23.0), True) != pytest.approx(expected)


def test_distant_road_and_straight_visual_plan_cannot_create_turn():
    p, world, nav = scenario(1, distance=100.0)
    assert visual_weight(p, world, nav.sections(), 2.81, 0.02, 0.12) == 0.0
    p, world, nav = scenario(1)
    straight = np.column_stack((np.arange(33.0), np.zeros((33, 2))))
    assert visual_weight(p, straight, nav.sections(), 2.81, 0.0, 0.0) == 1.0
    assert visual_weight(p, straight, nav.sections(), 2.81, 0.02, 0.12) == 0.0
    assert visual_weight(p, world, (), 2.81, 0.02, 0.12) == 0.0
    assert visual_weight(p, world, nav.sections(), 2.81, -0.02, -0.12) == 0.0


def test_previous_edge_cleared_on_route_change_or_cancellation():
    p, _, nav = scenario(1)
    nav.previous = 0
    nav.route = [1]
    assert len(nav.sections()) == 1
    nav.route = []
    assert not nav.sections()
    nav.previous = 1
    p = Pose(
        0.0,
        np.array([14.0, 33.0, 0.0]),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        2.0,
    )
    nav.go(p, 0)
    assert nav.previous == 0 and nav.route == [1, 0]
    assert nav.conflict


@pytest.mark.parametrize("lateral", [-4.13, 0.0, 4.13])
def test_distance_along_road_ignores_lane_offset_only_on_approach(lateral):
    roads = RoadMap(
        {
            "a": [[-50.0, 0.0, 0.0], 5.5, ["b"]],
            "b": [[0.0, 0.0, 0.0], 5.5, ["a", "c"]],
            "c": [[0.0, 30.0, 0.0], 5.5, ["b"]],
        }
    )
    nav = Navigator(roads)

    def pose(x, y):
        return Pose(0.0, np.array([x, y, 0.0]), np.eye(3), 0.0)

    nav.go(pose(-18.0, lateral), 2)
    assert nav.turn_distance == pytest.approx(18.0)
    assert nav.remaining == pytest.approx(48.0)
    nav.go(pose(-3.38, lateral), 1)
    assert nav.remaining == pytest.approx(3.38)
    nav.update(pose(-3.38, -8.0), recalc=False)
    assert nav.remaining > 8.0
    nav.update(pose(9.0, 0.0), recalc=False)
    assert nav.remaining == pytest.approx(9.0)


@pytest.mark.parametrize("side", [-1, 1])
def test_heading_lag_on_turn_exit_does_not_invent_another_turn(side):
    roads = RoadMap(
        {
            "a": [[-20.0, 0.0, 0.0], 4.0, ["b"]],
            "b": [[0.0, 0.0, 0.0], 4.0, ["c"]],
            "c": [[0.0, side * 15.0, 0.0], 4.0, ["d"]],
            "d": [[0.0, side * 80.0, 0.0], 4.0, []],
        }
    )
    nav = Navigator(roads)
    p = Pose(0.0, np.array([-12.0, 0.0, 0.0]), np.eye(3), 4.0)
    nav.go(p, 3)
    assert nav.desire(p) == (1 if side > 0 else 2)
    nav.update(Pose(0.1, np.array([0.0, side * 4.0, 0.0]), np.eye(3), 4.0))
    assert nav.route == [2, 3] and nav.previous == 1
    assert nav.desire(p) == 0 and nav.next_turn is None


@pytest.mark.parametrize("with_pulse", [True, False])
def test_missed_turn_can_rejoin_without_reverse_or_sticky_conflict(with_pulse):
    roads = RoadMap(
        {
            "a": [[-20.0, 0.0, 0.0], 4.0, ["b"]],
            "b": [[0.0, 0.0, 0.0], 4.0, ["c", "d"]],
            "c": [[0.0, 20.0, 0.0], 4.0, []],
            "d": [[25.0, 0.0, 0.0], 4.0, ["b", "e"]],
            "e": [[25.0, 30.0, 0.0], 4.0, ["c"]],
        }
    )
    nav = Navigator(roads)
    p = Pose(0.0, np.array([-12.0, 0.0, 0.0]), np.eye(3), 4.0)
    nav.go(p, 2)
    if with_pulse:
        assert nav.desire(p) == 1
    nav.update(Pose(0.1, np.array([10.0 if with_pulse else 18.0, 0.0, 0.0]), np.eye(3), 4.0))
    assert nav.route == [3, 4, 2] and nav.reroutes == 1 and not nav.conflict
    assert not nav.blocked and nav.last_pulse is None


@pytest.mark.parametrize("side", [-1, 1])
def test_two_bends_in_one_junction_have_a_single_maneuver_id(side):
    roads = RoadMap(
        {
            "a": [[-30.0, 0.0, 0.0], 4.0, ["b"]],
            "b": [[0.0, 0.0, 0.0], 4.0, ["c"]],
            "c": [[5.0, side * 5.0, 0.0], 4.0, ["d"]],
            "d": [[5.0, side * 30.0, 0.0], 4.0, []],
        }
    )
    nav = Navigator(roads)
    p = Pose(0.0, np.array([-12.0, 0.0, 0.0]), np.eye(3), 4.0)
    nav.go(p, 3)
    assert nav.desire(p) == (1 if side > 0 else 2)
    first = nav.last_pulse
    nav.update(Pose(0.1, np.array([3.0, side * 3.0, 0.0]), np.eye(3), 4.0))
    assert nav.previous == 1 and nav.turn_node == 2
    assert (nav.turn_node, nav.desire(p)) == first


def test_hidden_uturn_inside_intersection_is_replaced_by_forward_route():
    roads = RoadMap(
        {
            "a": [[-30.0, 0.0, 0.0], 4.0, ["b"]],
            "b": [[0.0, 0.0, 0.0], 4.0, ["c", "e"]],
            "c": [[0.0, 8.0, 0.0], 4.0, ["d"]],
            "d": [[-14.0, 8.0, 0.0], 4.0, []],
            "e": [[45.0, 0.0, 0.0], 4.0, ["f"]],
            "f": [[45.0, 45.0, 0.0], 4.0, ["d"]],
        }
    )
    nav = Navigator(roads)
    p = Pose(0.0, np.array([-12.0, 0.0, 0.0]), np.eye(3), 4.0)
    assert roads.path(1, 3) == [1, 2, 3]
    nav.go(p, 3)
    assert nav.route == [1, 4, 5, 3] and not nav.blocked
    assert nav.desire(p) == 0
    roads.links[1] = [2]
    nav.go(p, 3)
    assert nav.conflict and nav.desire(p) == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_slow_departure_with_lateral_drift_on_straight_road(side):
    from apex.control import Plan, Tracker
    from apex.types import Prediction

    # A shift of a few decimetres in the first few metres may resemble a
    # tight circle even though the path straightens and the action is neutral.
    p = Pose(0.0, np.zeros(3), np.eye(3), 0.95)
    graph = RoadMap(
        {
            "a": [[-10.0, 0.0, 0.0], 6.0, ["b"]],
            "b": [[75.0, 0.0, 0.0], 6.0, ["a", "c"]],
            "c": [[75.0, side * 50.0, 0.0], 4.0, ["b"]],
        }
    )
    nav = Navigator(graph)
    nav.previous, nav.route = 0, [1, 2]
    x = np.linspace(0.0, 16.0, 33)
    path = np.column_stack((x, side * 0.5 * (1.0 - np.exp(-x * x / 6.0)), x * 0.0))
    plan = Plan(p, Prediction(path, action=(side * 0.014, 0.1), details=dict(speed=np.ones(33))))
    tracker = Tracker(path_feedback=True)
    for _ in range(40):
        cmd = tracker.update(p, plan, 0.05, 0.205, sections=nav.sections())
    assert tracker.visual_mix["path_k"] * side > 0.06
    assert tracker.visual_mix["path_weight"] == 0.0
    assert cmd.steering == pytest.approx(np.arctan(-side * 0.014 * 2.81 / 2.5**2) / tracker.lock)
