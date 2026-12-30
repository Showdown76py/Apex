"""An approach lane ends when the visual preview reaches a turn."""

from dataclasses import replace

import numpy as np
import pytest

from apex.control import Plan, Tracker
from apex.guidance import Corridor, RouteIntent, TurnWindow
from apex.navigation import Navigator, RoadMap
from apex.types import Pose, Prediction


def test_driver_lane_change_does_not_apply_a_turn_correction():
    n, p, intent = intersection(-1)
    window = intent.corridor(n, p, 2.7)
    tracker = Tracker(path_feedback=True)
    tracker.update(
        p,
        forecast(p, -1, True),
        0.02,
        0.205,
        changing_lane=True,
        sections=n.sections(),
        corridor=window,
    )
    assert window.reference is None
    tracker.update(p, forecast(p, -1, True), 0.02, 0.205, sections=n.sections(), corridor=window)
    assert window.reference is not None


def intersection(side):
    # A short last map sample between the car and the intersection.
    roads = RoadMap(
        {
            "a": [[-50.0, 0.0, 0.0], 4.0, ["b"], [[1, 1]]],
            "b": [[-5.0, 0.0, 0.0], 4.0, ["a", "c"], [[1, 1], [1, 1]]],
            "c": [[0.0, 0.0, 0.0], 4.0, ["b", "d", "e"], [[1, 1], [1, 1], [1, 1]]],
            "d": [[0.0, 40.0 * side, 0.0], 4.0, ["c"], [[1, 1]]],
            "e": [[45.0, 0.0, 0.0], 4.0, ["c"], [[1, 1]]],
        }
    )
    p = Pose(0.0, np.array([-10.0, 2.0 * side, 0.0]), np.eye(3), 4.0)
    nav = Navigator(roads, left_traffic=side > 0)
    nav.go(p, 3)
    intent = RouteIntent(
        dict(
            traffic_lane=True,
            route_feedback=True,
            lane_margin=True,
            routing_desires=True,
            beam={"traffic": 4},
        )
    )
    code, _ = intent.request(nav, p, None, side > 0)
    assert code == (1 if side > 0 else 2)
    return nav, p, intent


def forecast(p, side, bend):
    a = np.linspace(0.0, np.pi / 2, 33)
    path = (
        8.0 * np.column_stack((np.sin(a), side * (1.0 - np.cos(a)), 0.0 * a))
        if bend
        else np.column_stack((12.0 * a, 0.0 * a, 0.0 * a))
    )
    details = dict(
        speed=[p.speed] * 33,
        desire="turnLeft" if side > 0 else "turnRight",
        desire_state=[0.0, float(side > 0), float(side < 0), 0.0, 0.0, 0.0, 0.0, 0.0],
        edges=[[6.0] * 33, [-6.0] * 33],
    )
    return Plan(p, Prediction(path, action=(0.0, 0.0), details=details))


@pytest.mark.parametrize("side", [-1, 1])
def test_no_straight_centering_as_the_preview_reaches_the_turn(side):
    n, p, intent = intersection(side)
    assert isinstance(intent.corridor(n, p, 2.7, side > 0), TurnWindow)
    far = replace(p, pos=np.array([-28.0, p.pos[1], 0.0]))
    n.update(far)
    assert isinstance(intent.corridor(n, far, 2.7, side > 0), Corridor)
    n.update(p)
    first = intent.corridor(n, p, 2.7, side > 0)
    assert isinstance(first, TurnWindow)
    n.go(p, 3)
    intent.request(n, p, None, side > 0)
    assert intent.corridor(n, p, 2.7, side > 0) is not first
    n.go(p, 4)
    assert isinstance(intent.corridor(n, p, 2.7, side > 0), Corridor)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "no_history",
        "expired",
        "moved",
        "lost",
        "edge",
        "wrong_request",
        "stopped",
        "short",
        "reverse",
    ],
)
def test_turn_evidence_is_temporary_and_bounded_by_current_vision(side, case):
    n, p, intent = intersection(side)
    window = intent.corridor(n, p, 2.7, side > 0)
    old = forecast(p, side, case != "no_history")
    assert window.adjust(p, old, 0, p.local(old.world), 2.7, 0.0) is None
    now = replace(p, t=0.1, pos=p.pos + np.array([0.4, 0.0, 0.0]))
    if case == "expired":
        now = replace(now, t=window.unwind + 0.01)
    if case == "moved":
        now = replace(now, pos=p.pos + np.array([3.0, 0.0, 0.0]))
    if case == "stopped":
        now = replace(now, speed=0.0)
    plan = forecast(now, side, False)
    if case == "lost":
        plan.details["desire_state"] = [0.0] * 8
    if case == "edge":
        plan.details["edges"] = [[0.9] * 33, [-0.9] * 33]
    if case == "wrong_request":
        plan.details["desire"] = "none"
    local = now.local(plan.world)
    if case == "short":
        local = local[:3]
    if case == "reverse":
        local[:, 1] = -side * 0.1 * local[:, 0]
    fit = window.adjust(now, plan, 0, local, 2.7, -side * 0.01 if case == "reverse" else 0.0)
    if case == "valid":
        assert fit and fit["route_k"] * side > 0.0 and not fit["lane_change"]
        assert fit["turn_evidence_s"] == pytest.approx(0.1)
    else:
        assert fit is None
