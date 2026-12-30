"""Evaluate road margins independently of any steering command."""

from types import SimpleNamespace

import numpy as np
import pytest

from apex.navigation import Section
from apex.types import BODY_HALF_WIDTH
from scripts.audit_bends import clearance, footprint, measure, plane, window


def straight(x=0.0, length=12.0, y=0.0, radius=1.8):
    return Section(np.array([x, y]), np.array([1.0, 0.0]), length, radius, False, (1, 0))


def samples(n=40):
    data = np.zeros((n, 9))
    data[:, 0] = np.arange(n) * 0.1
    data[:, 1] = np.arange(n)
    data[:, 4] = 1.0
    data[:, 7] = 10.0
    data[:, 8] = 1.0
    return data


def test_both_axles_projected_using_measured_directions():
    data = samples(2)
    data[:, 4:7] = [0.0, 0.8, 0.6]
    points = footprint(data, 3.0, 0.9)
    assert points.shape == (2, 3, 2, 2)
    np.testing.assert_allclose(points[0, 2], [[-0.9, 2.4], [0.9, 2.4]])
    np.testing.assert_allclose(points[1, 1], [[0.1, 1.2], [1.9, 1.2]])
    data[1, 5] = 0.0
    with pytest.raises(ValueError):
        footprint(data, 3.0)


def test_union_includes_the_corner_but_not_infinite_extensions():
    roads = [
        straight(),
        Section(np.array([12.0, 0.0]), np.array([0.0, 1.0]), 5.0, 2.0, False, (1, 0)),
    ]
    margin = clearance(
        np.array([[6.0, 1.0], [12.0, 0.0], [13.0, 5.0], [15.0, 9.0], [16.0, 0.0], [-3.0, 0.0]]),
        roads,
    )
    np.testing.assert_allclose(margin, [0.8, 2.0, 1.0, -3.0, -2.0, -1.2])


def test_measure_integrates_displacement_and_checks_human_control():
    data = samples(9)
    data[3:5, 2] = -1.5
    data[6, 8] = 0.0
    metrics = measure(data, [straight()], 2.8)
    expected = 1.8 - 1.5 - BODY_HALF_WIDTH
    assert metrics["margin"] == pytest.approx(expected)
    assert metrics["right"] == pytest.approx(expected)
    assert metrics["left"] > 0.0
    assert metrics["area"] == pytest.approx(-expected * 0.2)
    assert metrics["outside_s"] == pytest.approx(0.2)
    assert metrics["kmh_mean"] == pytest.approx(36.0)
    assert not metrics["auto"]
    data[-1, 0] = data[-2, 0]
    with pytest.raises(ValueError):
        measure(data, [straight()], 2.8)


def test_reject_opposite_direction_other_floor_and_clock_gap():
    data = samples()
    edge = straight()
    assert plane(data, edge, 0.0) == 7
    assert plane(data, edge, 10.0) is None
    data[:, 4] = -1.0
    assert plane(data, edge, 0.0) is None
    data[:, 4] = 1.0
    roads = SimpleNamespace(points=np.zeros((4, 3)), section=lambda a, b: straight(x=a * 12.0))
    route = [0, 1, 2, 3]
    segment, edges = window(roads, route, data, 1, 10.0)
    assert len(edges) == 2 and len(segment) == 13
    assert window(roads, route, data, 0, 10.0) is None
    assert window(roads, route, data, 4, 10.0) is None
    data[12:, 0] += 0.5
    assert window(roads, route, data, 1, 10.0) is None
