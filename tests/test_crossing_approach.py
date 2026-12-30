"""Only RGB-supported divider crossings upstream of the junction."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from apex.guidance import CrossingApproach, RouteIntent
from apex.navigation import Junction, Section
from apex.types import Pose


def example(side=1):
    a = Section(np.zeros(2), np.array([1.0, 0.0]), 40.0, 4.0, True, (1, 1))
    b = replace(a, start=np.array([40.0, 0.0]), direction=np.array([0.0, float(side)]))
    j = Junction(a, b, side)
    pose = Pose(0.0, np.array([18.0, -2.0 * side, 0.0]), np.eye(3), 5.0)
    plan = SimpleNamespace(details={"edges": np.tile([[7.0], [-7.0]], (1, 33))})
    x = np.arange(33, dtype=float)
    path = np.c_[x, side * 0.018 * x * x, np.zeros(33)]
    return CrossingApproach(j, 8.0, side < 0), pose, plan, path


@pytest.mark.parametrize("side", [-1, 1])
def test_divider_intrusion_reduces_early_swing_without_reversing_steering(side):
    c, p, plan, path = example(side)
    val = c.adjust(p, plan, 0, path, 2.8, 0.035 * side)
    assert val["crossing_intrusion"] > 0.0
    assert side * val["route_shift"] < 0.0
    assert 0.0 <= side * val["route_k"] < 0.035
    assert c.adjust(p, plan, 0, path, 2.8, -0.01 * side) is None
    assert c.adjust(p, plan, 0, path, 2.8, 0.0) is None
    assert c.adjust(p, plan, 0, path[:4], 2.8, 0.035 * side) is None
    assert c.adjust(p, plan, 0, path * np.array([1.0, -0.5, 1.0]), 2.8, 0.035 * side) is None
    # Leave a path that fits in its lane alone, even at the same turn.
    assert c.adjust(p, plan, 0, path * np.array([1.0, 0.04, 1.0]), 2.8, 0.035 * side) is None


@pytest.mark.parametrize(
    "case",
    [
        "opening",
        "behind",
        "far",
        "oneway",
        "unknown",
        "wrong_side",
        "noturn",
        "connector",
        "turning",
        "edges",
        "closed",
        "missing",
    ],
)
def test_no_assistance_outside_visible_and_mapped_approach(case):
    c, p, plan, path = example()
    a, b = c.junction.incoming, c.junction.outgoing
    if case == "opening":
        p.pos[0] = 33.2
    elif case == "behind":
        p.pos[0] = -14.0
    elif case == "far":
        p.pos[1] = 7.0
    elif case == "oneway":
        c.junction = replace(c.junction, incoming=replace(a, two_way=False))
    elif case == "unknown":
        c.junction = replace(c.junction, incoming=replace(a, lanes=(0, 0)))
    elif case == "wrong_side":
        c.left_traffic = True
    elif case == "noturn":
        c.junction = replace(c.junction, outgoing=replace(b, direction=a.direction))
    elif case == "connector":
        c.junction = replace(c.junction, outgoing=replace(b, start=np.array([52.0, 0.0])))
    elif case == "turning":
        p.rotation[:2, :2] = [[0.6, -0.8], [0.8, 0.6]]
    elif case == "edges":
        plan.details["edges"][1] = 2.0
    elif case == "closed":
        plan.details["edges"][:] = 0.0
    else:
        plan.details = None
    assert c.adjust(p, plan, 0, path, 2.8, 0.035) is None


@pytest.mark.parametrize("traffic,enabled", [(0, True), (1, True), (0, False)])
def test_approach_stays_opt_in_and_only_on_an_empty_course(traffic, enabled):
    c, p, _, _ = example()
    r = RouteIntent(
        {"route_feedback": True, "crossing_approach": enabled, "beam": {"traffic": traffic}}
    )
    nav = SimpleNamespace(
        route=[3],
        previous=2,
        conflict="",
        approach=lambda _: None,
        fork=lambda _: None,
        junction=lambda: c.junction,
    )
    option = r.corridor(nav, p, 2.8)
    assert isinstance(option, CrossingApproach) == (not traffic and enabled)
