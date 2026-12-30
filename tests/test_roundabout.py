"""Tangent roundabout exits with traffic, independent of any BeamNG level."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from apex.guidance import RouteIntent
from apex.navigation import Navigator, RoadMap
from apex.spring import DESIRES
from apex.types import Pose


def circle(side=-1, *, variant="", destination=13):
    # A two-lane ring, a one-lane exit tangent to the approach, and a
    # continuation bending 30 degrees back towards the central island.
    theta = np.arange(12) * np.pi / 6 - np.pi / 12
    xy = 22.0 * np.column_stack((np.sin(theta), side * np.cos(theta)))
    xy -= xy[1].copy()
    end = [12.0, -18.0 * side] if variant == "next_turn" else [26.0, 2.0 * side]
    xy = np.vstack((xy, [12.0, 0.0], end))
    links = [[(i + 1) % 12] for i in range(12)] + [[13], []]
    links[1].append(12)
    if variant == "open":
        links[9] = []
    elif variant == "two_way":
        links[5].append(4)
    elif variant == "ambiguous":
        xy = np.vstack((xy, xy[3] + [0.0, -side]))
        links[2].append(14)
        links.append([])
    elif variant == "other_cycle":
        links[11] = [2]
    elif variant == "bends_back":
        xy[6] *= 1.5

    def lanes(i, j):
        if variant == "unknown" and i == 6:
            return [0, 0]
        return [1 if j >= 12 and i != 2 else 2, 0]

    graph = RoadMap(
        {
            f"{i:02}": [[*pt, 0.0], 3.5, [f"{j:02}" for j in to], [lanes(i, j) for j in to]]
            for i, (pt, to) in enumerate(zip(xy, links))
        }
    )
    p = Pose(0.0, np.array([-6.0, 0.0, 0.0]), np.eye(3), 5.0)
    nav = Navigator(graph, left_traffic=side > 0)
    nav.go(p, destination)
    intent = RouteIntent(
        dict(traffic_lane=True, route_feedback=True, routing_desires=True, beam={"traffic": 4})
    )
    return nav, p, intent


@pytest.mark.parametrize("side", [-1, 1])
def test_exit_is_announced_once_per_route_without_a_lane_change(side):
    n, p, intent = circle(side)
    assert n.fork(p).leaves_ring and not n.fork(p).single_lane
    assert n.direction == ("Exit left in 6m" if side > 0 else "Exit right in 6m")
    assert n.desire(p) == 0
    assert intent.request(n, replace(p, speed=0.0), None) == (0, None)
    code, key = intent.request(n, p, None)
    assert DESIRES[code] == ("keepLeft" if side > 0 else "keepRight")
    assert key and intent.request(n, p, None) == (0, None)
    assert intent.change is None
    n.go(p, 13, rejoin=True)
    again, k2 = intent.request(n, p, None)
    assert again == code and k2 != key
    after = replace(p, pos=np.array([2.0, 0.0, 0.0]))
    n.update(after)
    assert intent.request(n, after, None) == (0, None)


@pytest.mark.parametrize(
    "variant", ["open", "two_way", "ambiguous", "other_cycle", "bends_back", "unknown"]
)
def test_a_lane_drop_alone_is_not_an_exit(variant):
    n, p, intent = circle(variant=variant)
    assert n.fork(p) and not n.fork(p).leaves_ring
    assert intent.request(n, p, None) == (0, None)
    assert intent.corridor(n, p, 2.7) is None


def test_nearby_opposite_turn_waits_until_after_the_exit():
    n, p, intent = circle(variant="next_turn")
    assert n.next_turn == "left" and n.direction == "Exit right in 6m"
    assert DESIRES[intent.request(n, p, None)[0]] == "keepRight"
    assert n.last_pulse is None
    after = replace(p, pos=np.array([5.0, 0.0, 0.0]))
    n.update(after)
    assert DESIRES[intent.request(n, after, None)[0]] == "turnLeft"


def test_staying_on_circle_does_not_announce_the_exit():
    n, p, intent = circle(destination=3)
    assert not n.fork(p).leaves_ring
    assert DESIRES[intent.request(n, p, None)[0]] == "turnLeft"
    assert intent.corridor(n, p, 2.7) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_exit_fit_uses_only_the_visible_road_and_requires_the_selected_branch(side):
    n, p, intent = circle(side)
    assert intent.corridor(n, p, 2.7) is None
    intent.request(n, p, None)
    corridor = intent.corridor(n, p, 2.7, side > 0)
    assert corridor and not corridor.change
    x = np.arange(15.0)
    trajectory = np.column_stack((x, -side * 0.035 * x**2, np.zeros_like(x)))
    plan = SimpleNamespace(
        details=dict(probs=np.zeros(4), edges=np.array([[4.0] * 33, [-4.0] * 33]))
    )

    def fit():
        return corridor.adjust(p, plan, 0, trajectory, 2.7, -side * 0.07)

    result = fit()
    assert result and result["route_shift"] * side > 0.0 and not result["lane_change"]
    plan.details["probs"][1 if side > 0 else 2] = 0.9
    assert fit() is None
    plan.details["probs"][:] = 0.0
    plan.details["edges"][:] = 0.0
    assert fit() is None
    plan.details.pop("edges")
    assert fit() is None
    n.conflict = "off route"
    assert intent.corridor(n, p, 2.7) is None
